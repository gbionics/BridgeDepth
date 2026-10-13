"""Build a ViT-S variant of a (ViT-L) BridgeDepth checkpoint and refit its mono->stereo interface.

Only `depth_feature_down` depends on the width of the monocular features (ViT-L: 128 ch, ViT-S: 32 ch).
It is a 4x4/stride-4 conv, i.e. a per-patch linear map, so it can be refit in closed form (ridge regression)
to reproduce the ViT-L depth prior from ViT-S features. Everything else is copied from the ViT-L checkpoint.

    python scripts/vits_variant.py --check-vitl          # sanity check: recovers the ViT-L conv from ViT-L features
    python scripts/vits_variant.py --output checkpoints/bridge_rvc_pretrain_vits_lin.pth
"""
import os, sys, argparse, logging
from glob import glob
code_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f'{code_dir}/../')
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from huggingface_hub import hf_hub_download

from bridgedepth.bridgedepth import BridgeDepth
from bridgedepth.config import CfgNode
from bridgedepth.utils.logger import setup_logger

INTERFACE_PREFIXES = ('mono.', 'depth_feature_down.')
SINTEL_ROOT = 'datasets/SintelStereo'
# Sintel scenes never used for fitting/training; used for held-out R^2 and distillation monitoring
HELDOUT_SCENES = ('bamboo_2', 'market_6')


def load_checkpoint(name_or_path):
    torch.serialization.add_safe_globals([CfgNode])
    if not os.path.exists(name_or_path):
        name_or_path = hf_hub_download(repo_id="aeolusguan/BridgeDepth", repo_type="model",
                                       filename=f"bridge_{name_or_path}.pth")
    return torch.load(name_or_path, map_location='cpu', weights_only=True)


def build_student(ckpt, encoder='vits'):
    """BridgeDepth with a DAv2-`encoder` mono branch and all non-interface weights from `ckpt`."""
    cfg = ckpt['model_config'].clone()
    cfg.defrost()
    cfg.BRIDGEDEPTH.ENCODER_VIT = encoder
    cfg.freeze()
    model = BridgeDepth(cfg, mono_pretrained=True)
    weights = {k: v for k, v in ckpt['model'].items() if not k.startswith(INTERFACE_PREFIXES)}
    missing, unexpected = model.load_state_dict(weights, strict=False)
    assert not unexpected, unexpected
    assert all(k.startswith(INTERFACE_PREFIXES) for k in missing), [k for k in missing if not k.startswith(INTERFACE_PREFIXES)]
    return model, cfg


def save_checkpoint(model, cfg, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    torch.save({'model': model.state_dict(), 'model_config': cfg}, path)


def sintel_pairs(split, passes=('clean', 'final')):
    """(left, right) Sintel stereo pairs; split is 'train' (all but HELDOUT_SCENES) or 'heldout'."""
    pairs = []
    for p in passes:
        for left in sorted(glob(os.path.join(SINTEL_ROOT, f'training/{p}_left/*/frame_*.png'))):
            scene = left.split('/')[-2]
            if (scene in HELDOUT_SCENES) == (split == 'heldout'):
                pairs.append((left, left.replace(f'{p}_left', f'{p}_right')))
    assert pairs, f'no Sintel pairs found under {SINTEL_ROOT}'
    return pairs


def load_image(path, device):
    img = np.array(Image.open(path).convert('RGB'))
    return torch.from_numpy(img).permute(2, 0, 1).float()[None].to(device)


@torch.no_grad()
def mono_features(model, img):
    """The raw monocular feature map (input of `depth_feature_down`), exactly as in BridgeDepth.forward."""
    inputs = model.prepare_input({'img1': img.clone(), 'img2': img.clone()})
    return model.mono.infer(inputs['image']).clone()


class RidgeStats:
    """Sufficient statistics for Y ~ [X, 1] W, accumulated in float64."""

    def __init__(self, d_in, d_out, device):
        self.xtx = torch.zeros(d_in + 1, d_in + 1, dtype=torch.float64, device=device)
        self.xty = torch.zeros(d_in + 1, d_out, dtype=torch.float64, device=device)
        self.ysum = torch.zeros(d_out, dtype=torch.float64, device=device)
        self.yy = torch.zeros((), dtype=torch.float64, device=device)
        self.n = 0

    def add(self, x, y):
        x = torch.cat([x, torch.ones_like(x[:, :1])], dim=1).double()
        y = y.double()
        self.xtx += x.T @ x
        self.xty += x.T @ y
        self.ysum += y.sum(0)
        self.yy += (y * y).sum()
        self.n += x.shape[0]

    def solve(self, alpha):
        d = self.xtx.shape[0] - 1
        reg = alpha * torch.diagonal(self.xtx)[:d].mean()
        eye = torch.eye(d + 1, dtype=torch.float64, device=self.xtx.device)
        eye[d, d] = 0  # bias is not regularized
        return torch.linalg.solve(self.xtx + reg * eye, self.xty)

    def r2(self, w):
        """1 - SSE/SST of predictions [X,1] w on the data accumulated in self."""
        sse = self.yy - 2 * (w * self.xty).sum() + (w * (self.xtx @ w)).sum()
        sst = self.yy - (self.ysum ** 2).sum() / self.n
        return (1 - sse / sst).item()


def patches(feat):
    """[B,C,H,W] -> [B*L, C*4*4] in the same (C, kh, kw) order as a Conv2d(k=4, s=4) weight."""
    return F.unfold(feat, kernel_size=4, stride=4).transpose(1, 2).flatten(0, 1)


@torch.no_grad()
def accumulate(teacher, feature_model, pairs, stats, logger, tag):
    for i, (left, _) in enumerate(pairs):
        img = load_image(left, teacher.device)
        target = teacher.depth_feature_down(mono_features(teacher, img))  # [1,128,h,w] ViT-L prior
        feat = mono_features(feature_model, img)
        stats.add(patches(feat), target.flatten(2).transpose(1, 2).flatten(0, 1))
        if (i + 1) % 100 == 0:
            logger.info(f'{tag}: {i + 1}/{len(pairs)} images')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher', default='rvc_pretrain', help='ViT-L checkpoint name or path')
    parser.add_argument('--output', default='checkpoints/bridge_rvc_pretrain_vits_lin.pth')
    parser.add_argument('--num-fit', type=int, default=600, help='Sintel training frames used for the fit')
    parser.add_argument('--num-heldout', type=int, default=150)
    parser.add_argument('--alphas', type=float, nargs='+', default=[0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    parser.add_argument('--check-vitl', action='store_true',
                        help='fit from ViT-L features instead; must recover the original depth_feature_down')
    args = parser.parse_args()
    logger = setup_logger(name='bridgedepth')
    device = torch.device('cuda')

    ckpt = load_checkpoint(args.teacher)
    teacher = BridgeDepth(ckpt['model_config'])
    teacher.load_state_dict(ckpt['model'])
    teacher = teacher.to(device).eval()

    if args.check_vitl:
        student, cfg = teacher, ckpt['model_config']
    else:
        student, cfg = build_student(ckpt)
        student = student.to(device).eval()
    conv = student.depth_feature_down
    d_in = conv.in_channels * 16

    rng = np.random.default_rng(0)
    fit_pairs, heldout_pairs = sintel_pairs('train'), sintel_pairs('heldout')
    fit_pairs = [fit_pairs[i] for i in rng.choice(len(fit_pairs), min(args.num_fit, len(fit_pairs)), replace=False)]
    heldout_pairs = [heldout_pairs[i] for i in rng.choice(len(heldout_pairs), min(args.num_heldout, len(heldout_pairs)), replace=False)]

    fit, heldout = RidgeStats(d_in, conv.out_channels, device), RidgeStats(d_in, conv.out_channels, device)
    accumulate(teacher, student, fit_pairs, fit, logger, 'fit')
    accumulate(teacher, student, heldout_pairs, heldout, logger, 'heldout')
    logger.info(f'{fit.n} fit patches, {heldout.n} held-out patches, {d_in}+1 -> {conv.out_channels} dims')

    best = None
    for alpha in args.alphas:
        w = fit.solve(alpha)
        r2_fit, r2_val = fit.r2(w), heldout.r2(w)
        logger.info(f'alpha={alpha:g}: R2 fit={r2_fit:.5f} held-out={r2_val:.5f}')
        if best is None or r2_val > best[1]:
            best = (alpha, r2_val, w)
    alpha, r2_val, w = best
    logger.info(f'selected alpha={alpha:g} (held-out R2={r2_val:.5f})')

    weight = w[:d_in].T.reshape(conv.weight.shape).float()
    bias = w[d_in].float()
    if args.check_vitl:
        ref_w = torch.cat([conv.weight.flatten(1).T, conv.bias[None]]).double()
        logger.info(f'original conv: held-out R2={heldout.r2(ref_w):.5f}; '
                    f'max|dW|={(weight - conv.weight).abs().max().item():.3e} (max|W|={conv.weight.abs().max().item():.3e}), '
                    f'max|db|={(bias - conv.bias).abs().max().item():.3e}')
        return

    with torch.no_grad():
        conv.weight.copy_(weight)
        conv.bias.copy_(bias)
    save_checkpoint(student, cfg, args.output)
    logger.info(f'saved {args.output}')


if __name__ == '__main__':
    main()
