"""Fit the linear adapter that lets BridgeDepth checkpoints (trained with ViT-L) run with a smaller encoder.

Only `depth_feature_down` sees the monocular features (ViT-L: 128 ch, ViT-S: 32 ch). It is a 4x4/stride-4 conv,
i.e. a linear map on 4x4 feature patches, so a linear map A from ViT-S patches to ViT-L patches, fitted here once
by ridge regression on Sintel frames, can be composed with the conv of any checkpoint (see BridgeDepth.from_pretrained).

    python scripts/vits_variant.py --check-vitl   # sanity check: ViT-L -> ViT-L must give the identity (R2 = 1)
    python scripts/vits_variant.py                # writes bridgedepth/adapters/vits_to_vitl.pth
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

SINTEL_ROOT = 'datasets/SintelStereo'
# Sintel scenes never used for fitting/training; used for held-out R^2 and distillation monitoring
HELDOUT_SCENES = ('bamboo_2', 'market_6')


def load_checkpoint(name_or_path):
    torch.serialization.add_safe_globals([CfgNode])
    if not os.path.exists(name_or_path):
        name_or_path = hf_hub_download(repo_id="aeolusguan/BridgeDepth", repo_type="model",
                                       filename=f"bridge_{name_or_path}.pth")
    return torch.load(name_or_path, map_location='cpu', weights_only=True)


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
        stats.add(patches(mono_features(feature_model, img)), patches(mono_features(teacher, img)))
        if (i + 1) % 100 == 0:
            logger.info(f'{tag}: {i + 1}/{len(pairs)} images')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher', default='rvc_pretrain', help='any checkpoint with the ViT-L mono branch')
    parser.add_argument('--encoder', default='vits')
    parser.add_argument('--output', default=None, help='default: bridgedepth/adapters/<encoder>_to_vitl.pth')
    parser.add_argument('--num-fit', type=int, default=600, help='Sintel training frames used for the fit')
    parser.add_argument('--num-heldout', type=int, default=150)
    parser.add_argument('--alphas', type=float, nargs='+', default=[0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    parser.add_argument('--check-vitl', action='store_true',
                        help='fit from ViT-L features instead; must recover the identity')
    args = parser.parse_args()
    logger = setup_logger(name='bridgedepth')
    device = torch.device('cuda')

    ckpt = load_checkpoint(args.teacher)
    teacher = BridgeDepth(ckpt['model_config'])
    teacher.load_state_dict(ckpt['model'])
    teacher = teacher.to(device).eval()

    if args.check_vitl:
        student = teacher
    else:
        cfg = ckpt['model_config'].clone()
        cfg.defrost()
        cfg.BRIDGEDEPTH.ENCODER_VIT = args.encoder
        student = BridgeDepth(cfg, mono_pretrained=True).to(device).eval()  # only its mono branch is used
    d_in, d_out = student.mono.feature_dim * 16, teacher.mono.feature_dim * 16

    rng = np.random.default_rng(0)
    fit_pairs, heldout_pairs = sintel_pairs('train'), sintel_pairs('heldout')
    fit_pairs = [fit_pairs[i] for i in rng.choice(len(fit_pairs), min(args.num_fit, len(fit_pairs)), replace=False)]
    heldout_pairs = [heldout_pairs[i] for i in rng.choice(len(heldout_pairs), min(args.num_heldout, len(heldout_pairs)), replace=False)]

    fit, heldout = RidgeStats(d_in, d_out, device), RidgeStats(d_in, d_out, device)
    accumulate(teacher, student, fit_pairs, fit, logger, 'fit')
    accumulate(teacher, student, heldout_pairs, heldout, logger, 'heldout')
    logger.info(f'{fit.n} fit patches, {heldout.n} held-out patches, {d_in}+1 -> {d_out} dims')

    best = None
    for alpha in args.alphas:
        w = fit.solve(alpha)
        r2_fit, r2_val = fit.r2(w), heldout.r2(w)
        logger.info(f'alpha={alpha:g}: R2 fit={r2_fit:.5f} held-out={r2_val:.5f}')
        if best is None or r2_val > best[1]:
            best = (alpha, r2_val, w)
    alpha, r2_val, w = best
    logger.info(f'selected alpha={alpha:g} (held-out R2={r2_val:.5f})')

    if args.check_vitl:
        identity = torch.cat([torch.eye(d_in), torch.zeros(1, d_in)]).double().to(device)
        logger.info(f'max |A - identity| = {(w - identity).abs().max().item():.3e}')
        return

    output = args.output or os.path.join(code_dir, '..', 'bridgedepth', 'adapters', f'{args.encoder}_to_vitl.pth')
    os.makedirs(os.path.dirname(output), exist_ok=True)
    torch.save({'weight': w.float().cpu(), 'alpha': alpha, 'heldout_r2': r2_val}, output)
    logger.info(f'saved {output}')


if __name__ == '__main__':
    main()
