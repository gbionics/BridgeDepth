"""Benchmark BridgeDepth checkpoints that differ in their monocular backbone (e.g. ViT-L vs ViT-S).

Per model: disparity metrics (ETH3D, Middlebury-Q/H), metric-depth metrics from each scene's calib.txt,
agreement with a reference model (no GT needed), latency / memory, and side-by-side disparity images.
Results are merged into <out>/results.json, so models can be benchmarked incrementally.

    python scripts/bench_backbones.py --models vitl=rvc_pretrain vits_lin=checkpoints/bridge_rvc_pretrain_vits_lin.pth
"""
import os, sys, argparse, json, re, subprocess
from glob import glob
from collections import OrderedDict
code_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f'{code_dir}/../')
import numpy as np
import cv2
import torch
from PIL import Image

from bridgedepth.bridgedepth import BridgeDepth
from bridgedepth.dataloader import datasets
from bridgedepth.utils import frame_utils
from bridgedepth.utils.eval_disp import DispEvaluator
from bridgedepth.utils.logger import setup_logger

# thresholds / valid-pixel rules as in configs/zero_shot_evaluation.yaml, plus bad-3 everywhere
EVAL_SETTINGS = {
    'eth3d': dict(thres=['1.0', '3.0'], only_valid=True, max_disp=None),
    'middlebury_Q': dict(thres=['2.0', '3.0'], only_valid=False, max_disp=1000),
    'middlebury_H': dict(thres=['2.0', '3.0'], only_valid=False, max_disp=1000),
    'kitti_2015_trainval': dict(thres=['3.0'], only_valid=True, max_disp=None),
    'kitti_2012_trainval': dict(thres=['3.0'], only_valid=True, max_disp=None),
}
VIS_SCENES = {'eth3d': ['delivery_area_1l', 'playground_1l'], 'middlebury_Q': ['Adirondack', 'Vintage'],
              'middlebury_H': [], 'kitti_2015_trainval': [], 'kitti_2012_trainval': []}


def build_dataset(name):
    if name == 'eth3d':
        return datasets.ETH3D(split='training')
    if name.startswith('middlebury_'):
        # MiddEval3 training split at the given resolution (datasets.Middlebury needs the F split on disk)
        split = name.replace('middlebury_', '')
        dataset = datasets.StereoDataset(sparse=True, reader=frame_utils.readDispMiddlebury)
        for scene in sorted(glob(f'datasets/Middlebury/MiddEval3/training{split}/*')):
            dataset.image_list.append([f'{scene}/im0.png', f'{scene}/im1.png'])
            dataset.disparity_list.append(f'{scene}/disp0GT.pfm')
        assert dataset.image_list, f'no MiddEval3 training{split} scenes found'
        return dataset
    if 'kitti' in name:
        return datasets.KITTI(image_set=name)
    raise ValueError(name)


def sample_key(name, left_path):
    """Unique per-pair name: the scene folder (ETH3D, Middlebury) or the frame name (KITTI)."""
    if 'kitti' in name:
        return os.path.splitext(os.path.basename(left_path))[0]
    return left_path.split('/')[-2]


def read_calib(scene_dir):
    """focal (px), baseline (m), doffs (px) from a Middlebury-style calib.txt (also used by ETH3D)."""
    path = os.path.join(scene_dir, 'calib.txt')
    if not os.path.exists(path):
        return None
    text = open(path).read()
    focal = float(re.search(r'cam0=\[([\d.eE+-]+)', text).group(1))
    baseline = float(re.search(r'baseline=([\d.eE+-]+)', text).group(1)) / 1000.0  # mm -> m
    doffs = float(re.search(r'doffs=([\d.eE+-]+)', text).group(1))
    return focal, baseline, doffs


class DepthMetrics:
    """Metric-depth errors on GT-valid pixels with GT depth <= max_depth; predicted depth is clipped to
    max_depth (far points / near-zero disparities would otherwise dominate RMSE)."""

    def __init__(self, max_depth):
        self.max_depth = max_depth
        self.rows = []

    def add(self, disp_pr, disp_gt, valid, calib):
        focal, baseline, doffs = calib
        valid = valid & (disp_gt > 0)
        z_gt = focal * baseline / (disp_gt[valid] + doffs)
        z_pr = focal * baseline / (disp_pr[valid].clamp_min(1e-3) + doffs)
        near = z_gt <= self.max_depth
        z_gt, z_pr = z_gt[near], z_pr[near].clamp(max=self.max_depth)  # clip predictions as in standard depth eval
        ratio = torch.maximum(z_pr / z_gt, z_gt / z_pr)
        self.rows.append([((z_pr - z_gt).abs() / z_gt).mean().item(), ((z_pr - z_gt) ** 2).mean().sqrt().item(),
                          (ratio < 1.05).float().mean().item() * 100, (ratio < 1.25).float().mean().item() * 100,
                          z_gt.median().item()])

    def evaluate(self):
        if not self.rows:
            return {}
        m = np.mean(self.rows, axis=0)
        return {'abs_rel': m[0], 'rmse_m': m[1], 'delta_1.05': m[2], 'delta_1.25': m[3], 'median_gt_depth_m': m[4]}


def load_model(spec, device):
    """'checkpoint' or 'checkpoint@encoder', e.g. 'rvc_pretrain@vits'."""
    name_or_path, _, encoder = spec.partition('@')
    model = BridgeDepth.from_pretrained(name_or_path, encoder=encoder)
    return model.to(device).eval()


def model_info(model):
    n_mono = sum(p.numel() for p in model.mono.parameters())
    n_all = sum(p.numel() for p in model.parameters())
    return {'encoder': model.encoder, 'params_mono_M': n_mono / 1e6, 'params_rest_M': (n_all - n_mono) / 1e6,
            'params_total_M': n_all / 1e6}


@torch.no_grad()
def evaluate_dataset(model, name, pred_dir, ref_dir, max_depth, logger):
    dataset = build_dataset(name)
    settings = EVAL_SETTINGS[name]
    disp_eval = DispEvaluator(thres=settings['thres'], only_valid=settings['only_valid'],
                              max_disp=settings['max_disp'], eval_prop=True, divis_by=16)
    disp_eval.reset()
    depth_eval = DepthMetrics(max_depth)
    agree = []
    os.makedirs(pred_dir, exist_ok=True)
    for idx in range(len(dataset)):
        sample = dataset[idx]
        inputs = {k: sample[k][None] for k in ('img1', 'img2', 'disp', 'valid')}
        outputs = model({'img1': inputs['img1'].clone(), 'img2': inputs['img2'].clone()})
        disp_eval.process(inputs, {k: outputs[k] for k in ('disp_pred', 'proposal')})

        disp_pr = outputs['disp_pred'][0].float()
        disp_gt = sample['disp'].to(disp_pr.device)
        max_disp = np.inf if settings['max_disp'] is None else settings['max_disp']
        valid = disp_gt < max_disp
        if settings['only_valid']:
            valid = valid & sample['valid'].to(disp_pr.device)
        calib = read_calib(os.path.dirname(dataset.image_list[idx][0]))
        if calib is not None:
            depth_eval.add(disp_pr, disp_gt, valid, calib)

        key = sample_key(name, dataset.image_list[idx][0])
        np.save(os.path.join(pred_dir, f'{key}.npy'), disp_pr.cpu().numpy())
        ref_path = os.path.join(ref_dir, f'{key}.npy') if ref_dir else None
        if ref_path and os.path.exists(ref_path):
            err = (disp_pr - torch.from_numpy(np.load(ref_path)).to(disp_pr.device)).abs()
            agree.append([err.mean().item(), (err > 1).float().mean().item() * 100])

    res = OrderedDict(disp_eval.evaluate()['disp'])
    res.update(depth_eval.evaluate())
    if agree:
        res['epe_vs_ref'], res['bad1_vs_ref'] = np.mean(agree, axis=0).tolist()
    res['num_pairs'] = len(dataset)
    logger.info(f'{name}: ' + ', '.join(f'{k}={v:.4g}' for k, v in res.items()))
    return res


def gpu_power_limit():
    """Currently enforced GPU power limit in W (laptop GPUs change it with the power source)."""
    try:
        out = subprocess.check_output(['nvidia-smi', '-q', '-d', 'POWER'], text=True)
        return float(re.search(r'Current Power Limit\s*:\s*([\d.]+)\s*W', out).group(1))
    except (OSError, subprocess.CalledProcessError, AttributeError):
        return None


@torch.no_grad()
def benchmark_speed(model, resolutions, device, warmup=10, iters=50):
    results = {}
    for res in resolutions:
        h, w = map(int, res.split('x'))
        img1 = torch.rand(1, 3, h, w, device=device) * 255
        img2 = torch.rand(1, 3, h, w, device=device) * 255
        for precision in ('fp32', 'fp16'):
            def run():
                with torch.autocast('cuda', dtype=torch.float16, enabled=precision == 'fp16'):
                    return model({'img1': img1.clone(), 'img2': img2.clone()})

            def run_mono():
                image = model.prepare_input({'img1': img1.clone(), 'img2': img2.clone()})['image']
                return model.mono.infer(image)  # always fp16 autocast internally

            row = {}
            for key, fn in (('total_ms', run), ('mono_ms', run_mono)):
                for _ in range(warmup):
                    fn()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                times = []
                for _ in range(iters):
                    start.record()
                    fn()
                    end.record()
                    torch.cuda.synchronize()
                    times.append(start.elapsed_time(end))
                row[key] = float(np.median(times))
                if key == 'total_ms':
                    row['peak_mem_GB'] = torch.cuda.max_memory_allocated() / 2**30
            row['mono_share_%'] = 100 * row['mono_ms'] / row['total_ms']
            row['gpu_power_limit_W'] = gpu_power_limit()
            results[f'{res}_{precision}'] = row
    return results


def colorize(disp, vmin, vmax, cmap=cv2.COLORMAP_TURBO):
    norm = np.clip((disp - vmin) / max(vmax - vmin, 1e-6), 0, 1)
    return cv2.applyColorMap((norm * 255).astype(np.uint8), cmap)[:, :, ::-1]


def label(img, text):
    img = np.ascontiguousarray(img)
    cv2.putText(img, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def make_grid(left, preds, ref_name, gt=None, max_diff=4.0, width=480):
    """left | GT | each model on a shared color range, then |model - ref| for the other models."""
    ref = preds[ref_name] if ref_name in preds else next(iter(preds.values()))
    valid_ref = ref[np.isfinite(ref)]
    vmin, vmax = np.percentile(valid_ref, 1), np.percentile(valid_ref, 99)
    panels = [label(left, 'left')]
    if gt is not None:
        gt_vis = colorize(np.where(np.isfinite(gt) & (gt < 1000), gt, 0), vmin, vmax)
        gt_vis[~(np.isfinite(gt) & (gt < 1000) & (gt > 0))] = 0
        panels.append(label(gt_vis, 'GT'))
    for name, disp in preds.items():
        panels.append(label(colorize(disp, vmin, vmax), name))
    for name, disp in preds.items():
        if name != ref_name and ref_name in preds:
            panels.append(label(colorize(np.abs(disp - ref), 0, max_diff, cv2.COLORMAP_INFERNO),
                                f'|{name}-{ref_name}| (0-{max_diff:g}px)'))
    h, w = left.shape[:2]
    size = (width, int(round(h * width / w)))
    panels = [cv2.resize(p, size, interpolation=cv2.INTER_NEAREST) for p in panels]
    cols = 3
    while len(panels) % cols:
        panels.append(np.zeros_like(panels[0]))
    rows = [np.concatenate(panels[i:i + cols], axis=1) for i in range(0, len(panels), cols)]
    return np.concatenate(rows, axis=0)


def read_rgb(path):
    return np.array(Image.open(path).convert('RGB'))


@torch.no_grad()
def predict_pair(model, left, right, device):
    sample = {'img1': torch.from_numpy(left).permute(2, 0, 1).float()[None].to(device),
              'img2': torch.from_numpy(right).permute(2, 0, 1).float()[None].to(device)}
    return model(sample)['disp_pred'][0].float().cpu().numpy()


def custom_pairs(args):
    pairs = [('demo', 'assets/left.png', 'assets/right.png')]
    if args.input:
        left = sorted(glob(os.path.join(args.input[0], '*.png')) + glob(os.path.join(args.input[0], '*.jpg')))
        right = sorted(glob(os.path.join(args.input[1], '*.png')) + glob(os.path.join(args.input[1], '*.jpg')))
        assert len(left) == len(right) > 0
        pairs += [(os.path.splitext(os.path.basename(l))[0], l, r) for l, r in zip(left, right)]
    return pairs


def load_pair(left_path, right_path, w_max=1024):
    """Same down-scaling rule as demo.py (images wider than 1024 px are resized)."""
    left, right = read_rgb(left_path), read_rgb(right_path)
    if left.shape[1] > w_max:
        s = w_max / left.shape[1]
        left = cv2.resize(left, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
        right = cv2.resize(right, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
    return left, right


def fmt(v):
    return f'{v:.3f}' if isinstance(v, float) else str(v)


def write_report(results, path, ref, max_depth):
    lines = ['# BridgeDepth rvc_pretrain: monocular backbone benchmark', '']
    models = list(results['models'].keys())
    lines += ['## Models', '', '| model | checkpoint | encoder | mono params (M) | rest params (M) |', '|---|---|---|---|---|']
    for m in models:
        info = results['models'][m]
        lines.append(f"| {m} | `{info['checkpoint']}` | {info['encoder']} | {info['params_mono_M']:.1f} | {info['params_rest_M']:.1f} |")
    datasets_seen = []
    for m in models:
        for d in results['models'][m].get('accuracy', {}):
            if d not in datasets_seen:
                datasets_seen.append(d)
    for d in datasets_seen:
        keys = []
        for m in models:
            for k in results['models'][m].get('accuracy', {}).get(d, {}):
                if k not in keys and k != 'num_pairs':
                    keys.append(k)
        lines += ['', f'## {d} (disparity: px / %; depth (GT <= {max_depth:g} m): m / %; *_vs_ref against `{ref}`)', '',
                  '| model | ' + ' | '.join(keys) + ' |', '|---' * (len(keys) + 1) + '|']
        for m in models:
            r = results['models'][m].get('accuracy', {}).get(d)
            if r:
                lines.append(f'| {m} | ' + ' | '.join(fmt(r.get(k, '')) for k in keys) + ' |')
    speed_keys = []
    for m in models:
        for k in results['models'][m].get('speed', {}):
            if k not in speed_keys:
                speed_keys.append(k)
    if speed_keys:
        lines += ['', '## Speed (median of 50 runs, batch 1, RTX 5090 Laptop GPU)', '',
                  '| model | input | total ms | mono ms | mono share % | peak mem GB | GPU power limit W |',
                  '|---|---|---|---|---|---|---|']
        for k in speed_keys:
            for m in models:
                r = results['models'][m].get('speed', {}).get(k)
                if r:
                    lines.append(f"| {m} | {k} | {r['total_ms']:.1f} | {r['mono_ms']:.1f} | {r['mono_share_%']:.0f} | "
                                 f"{r['peak_mem_GB']:.2f} | {r.get('gpu_power_limit_W') or 'n/a'} |")
    lines += ['', 'Visual comparisons: `vis/*.png`.', '']
    with open(path, 'w') as f:
        f.write('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', required=True, help='name=checkpoint[@encoder], e.g. vits=rvc_pretrain@vits')
    parser.add_argument('--ref', default='vitl', help='reference model for *_vs_ref metrics and diff images')
    parser.add_argument('--datasets', nargs='+', default=['eth3d', 'middlebury_Q', 'middlebury_H'])
    parser.add_argument('--resolutions', nargs='+', default=['384x768', '540x960', '720x1280'])
    parser.add_argument('--input', nargs=2, default=None, metavar=('LEFT_DIR', 'RIGHT_DIR'),
                        help='extra unlabeled stereo pairs for agreement metrics and images')
    parser.add_argument('--out', default='bench_out')
    parser.add_argument('--skip-speed', action='store_true')
    parser.add_argument('--max-depth', type=float, default=20.0, help='depth metrics only for GT depth <= this (m)')
    args = parser.parse_args()

    logger = setup_logger(args.out, name='bridgedepth')
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda')
    results_path = os.path.join(args.out, 'results.json')
    results = json.load(open(results_path)) if os.path.exists(results_path) else {'models': {}}
    models = OrderedDict(m.split('=', 1) for m in args.models)
    # run the reference first so the others can be compared against its cached predictions
    order = sorted(models, key=lambda m: m != args.ref)

    for name in order:
        logger.info(f'==== {name}: {models[name]}')
        model = load_model(models[name], device)
        entry = results['models'].setdefault(name, {})
        entry.update(checkpoint=models[name], **model_info(model))
        accuracy = entry.setdefault('accuracy', {})
        for d in args.datasets:
            ref_dir = os.path.join(args.out, 'preds', args.ref, d) if name != args.ref else None
            accuracy[d] = evaluate_dataset(model, d, os.path.join(args.out, 'preds', name, d), ref_dir,
                                           args.max_depth, logger)
        # unlabeled pairs: agreement with the reference only
        agree = []
        for tag, l, r in custom_pairs(args):
            disp = predict_pair(model, *load_pair(l, r), device)
            pred_dir = os.path.join(args.out, 'preds', name, 'custom')
            os.makedirs(pred_dir, exist_ok=True)
            np.save(os.path.join(pred_dir, f'{tag}.npy'), disp)
            ref_path = os.path.join(args.out, 'preds', args.ref, 'custom', f'{tag}.npy')
            if name != args.ref and os.path.exists(ref_path):
                err = np.abs(disp - np.load(ref_path))
                agree.append([err.mean(), (err > 1).mean() * 100])
        if agree:
            accuracy['custom_pairs'] = {'epe_vs_ref': float(np.mean(agree, axis=0)[0]),
                                        'bad1_vs_ref': float(np.mean(agree, axis=0)[1]), 'num_pairs': len(agree)}
        if not args.skip_speed:
            torch.backends.cudnn.benchmark = True
            entry['speed'] = benchmark_speed(model, args.resolutions, device)
            torch.backends.cudnn.benchmark = False
            logger.info(f'speed: {json.dumps(entry["speed"])}')
        del model
        torch.cuda.empty_cache()
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)

    # visual grids from all cached predictions (every model benchmarked so far)
    vis_dir = os.path.join(args.out, 'vis')
    os.makedirs(vis_dir, exist_ok=True)
    all_models = list(results['models'].keys())
    for d in args.datasets:
        dataset = build_dataset(d)
        for idx, (l, r) in enumerate(dataset.image_list):
            key = sample_key(d, l)
            if key not in VIS_SCENES.get(d, []):
                continue
            preds = OrderedDict((m, np.load(p)) for m in all_models
                                if os.path.exists(p := os.path.join(args.out, 'preds', m, d, f'{key}.npy')))
            gt = dataset[idx]['disp'].numpy()
            grid = make_grid(read_rgb(l), preds, args.ref, gt=gt)
            Image.fromarray(grid).save(os.path.join(vis_dir, f'{d}_{key}.png'))
    for tag, l, r in custom_pairs(args):
        preds = OrderedDict((m, np.load(p)) for m in all_models
                            if os.path.exists(p := os.path.join(args.out, 'preds', m, 'custom', f'{tag}.npy')))
        grid = make_grid(load_pair(l, r)[0], preds, args.ref)
        Image.fromarray(grid).save(os.path.join(vis_dir, f'custom_{tag}.png'))

    write_report(results, os.path.join(args.out, 'report.md'), args.ref, args.max_depth)
    logger.info(f'wrote {results_path}, {os.path.join(args.out, "report.md")} and {vis_dir}/')


if __name__ == '__main__':
    main()
