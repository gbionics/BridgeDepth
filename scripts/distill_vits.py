"""Label-free distillation of a ViT-S BridgeDepth student from the ViT-L teacher.

The student starts from the teacher with ViT-S and the linear adapter (BridgeDepth.from_pretrained(..., encoder='vits')). Its mono branch and stereo feature backbone stay frozen;
the mono->stereo interface, the alignment blocks and the output heads are trained to reproduce the teacher's
outputs on Sintel stereo crops (Sintel GT is not used). The teacher disparity is the target of the original
BridgeDepth criterion, plus an MSE term on the depth prior.

    python scripts/distill_vits.py --output checkpoints/bridge_rvc_pretrain_vits_distill.pth --iters 15000
"""
import os, sys, argparse, time
code_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f'{code_dir}/../')
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from bridgedepth.bridgedepth import BridgeDepth
from bridgedepth.config import get_cfg
from bridgedepth.dataloader import datasets
from bridgedepth.loss import build_criterion
from bridgedepth.utils import misc
from bridgedepth.utils.logger import setup_logger
from vits_variant import load_checkpoint, save_checkpoint, sintel_pairs, load_image, SINTEL_ROOT, HELDOUT_SCENES

TRAINABLE_PREFIXES = ('depth_feature_down.', 'stereo_encoder.dpn.prior_proj.', 'align_0.', 'align_1.',
                      'infer_head.', 'infer_score_head.', 'refine_head.', 'mono_output.')


def load_model(name_or_path, device):
    ckpt = load_checkpoint(name_or_path)
    model = BridgeDepth(ckpt['model_config'])
    model.load_state_dict(ckpt['model'])
    return model.to(device), ckpt['model_config']


def build_train_set(cfg):
    aug_params = {'crop_size': list(cfg.DATASETS.CROP_SIZE), 'min_scale': cfg.DATASETS.SPATIAL_SCALE[0],
                  'max_scale': cfg.DATASETS.SPATIAL_SCALE[1], 'do_flip': False, 'yjitter': cfg.DATASETS.YJITTER,
                  'saturation_range': cfg.DATASETS.SATURATION_RANGE}
    dataset = datasets.SintelStereo(aug_params, root=SINTEL_ROOT)
    keep = [i for i, (left, _) in enumerate(dataset.image_list) if left.split('/')[-2] not in HELDOUT_SCENES]
    dataset.image_list = [dataset.image_list[i] for i in keep]
    dataset.disparity_list = [dataset.disparity_list[i] for i in keep]
    return dataset


@torch.no_grad()
def heldout_agreement(student, teacher, pairs, device):
    """Mean EPE / bad-1 of student vs teacher disparity on held-out Sintel frames."""
    student.eval()
    epe, bad1 = [], []
    for left, right in pairs:
        sample = {'img1': load_image(left, device), 'img2': load_image(right, device)}
        d_t = teacher({k: v.clone() for k, v in sample.items()})['disp_pred']
        d_s = student({k: v.clone() for k, v in sample.items()})['disp_pred']
        err = (d_s - d_t).abs()
        epe.append(err.mean().item())
        bad1.append((err > 1).float().mean().item() * 100)
    student.train()
    return float(np.mean(epe)), float(np.mean(bad1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher', default='rvc_pretrain')
    parser.add_argument('--init', default='', help='ViT-S checkpoint to start from (default: teacher + adapter)')
    parser.add_argument('--output', default='checkpoints/bridge_rvc_pretrain_vits_distill.pth')
    parser.add_argument('--config-file', default='configs/rvc_pretrain.yaml', help='loss weights and augmentation')
    parser.add_argument('--iters', type=int, default=15000)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--prior-weight', type=float, default=1.0, help='weight of the normalized depth-prior MSE')
    parser.add_argument('--eval-period', type=int, default=1000)
    parser.add_argument('--num-heldout', type=int, default=60)
    parser.add_argument('--log-dir', default='checkpoints/distill_vits')
    args = parser.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    logger = setup_logger(args.log_dir, name='bridgedepth')
    logger.info(f'Arguments: {args}')
    misc.seed_all_rng(0)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device('cuda')

    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.freeze()

    teacher, _ = load_model(args.teacher, device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    if args.init:
        student, student_cfg = load_model(args.init, device)
    else:
        student = BridgeDepth.from_pretrained(args.teacher, encoder='vits').to(device)
        student_cfg = student.model_config
    assert student_cfg.BRIDGEDEPTH.ENCODER_VIT == 'vits'

    trainable = []
    for name, p in student.named_parameters():
        p.requires_grad = name.startswith(TRAINABLE_PREFIXES)
        if p.requires_grad:
            trainable.append(p)
    logger.info(f'trainable params: {sum(p.numel() for p in trainable) / 1e6:.2f}M '
                f'of {sum(p.numel() for p in student.parameters()) / 1e6:.2f}M')

    def set_train_mode():
        student.train()
        student.stereo_encoder.backbone.eval()  # frozen: disable drop-path

    criterion = build_criterion(cfg)
    weight_dict = criterion.weight_dict
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=cfg.SOLVER.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, args.iters + 100, pct_start=0.05,
                                                    cycle_momentum=False, anneal_strategy='cos')

    train_set = build_train_set(cfg)
    loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                         num_workers=cfg.DATALOADER.NUM_WORKERS, pin_memory=True, drop_last=True)
    rng = np.random.default_rng(0)
    heldout = sintel_pairs('heldout')
    heldout = [heldout[i] for i in sorted(rng.choice(len(heldout), min(args.num_heldout, len(heldout)), replace=False))]
    logger.info(f'{len(train_set)} training pairs, {len(heldout)} held-out pairs')

    writer = SummaryWriter(args.log_dir)
    epe, bad1 = heldout_agreement(student, teacher, heldout, device)
    logger.info(f'step 0: held-out student-vs-teacher EPE={epe:.3f} bad1={bad1:.2f}%')
    writer.add_scalar('heldout/epe_vs_teacher', epe, 0)

    set_train_mode()
    step, t0 = 0, time.time()
    while step < args.iters:
        for sample in loader:
            img1, img2 = sample['img1'].to(device), sample['img2'].to(device)
            with torch.no_grad():
                t_in = {'img1': img1.clone(), 'img2': img2.clone()}
                target = teacher(t_in)['disp_pred']
                prior_t = t_in['depth_prior']

            s_in = {'img1': img1, 'img2': img2}
            outputs = student(s_in)
            targets = {'disp': target, 'valid': torch.ones_like(target, dtype=torch.bool)}
            loss_dict = criterion(outputs, targets, log=True)
            loss_dict['loss_prior'] = F.mse_loss(s_in['depth_prior'], prior_t) / prior_t.var()
            loss = sum(loss_dict[k] * weight_dict[k] for k in loss_dict if k in weight_dict)
            loss = loss + args.prior_weight * loss_dict['loss_prior']

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, cfg.SOLVER.GRAD_CLIP)
            optimizer.step()
            scheduler.step()
            step += 1

            if step % 20 == 0:
                writer.add_scalar('train/loss', loss.item(), step)
                for k in ('loss_disp', 'loss_prior', 'epe_train'):
                    writer.add_scalar(f'train/{k}', loss_dict[k].item(), step)
            if step % 100 == 0:
                rate = (time.time() - t0) / step
                logger.info(f'step {step}/{args.iters} loss={loss.item():.3f} disp={loss_dict["loss_disp"].item():.3f} '
                            f'prior={loss_dict["loss_prior"].item():.3f} epe_vs_teacher={loss_dict["epe_train"].item():.3f} '
                            f'lr={scheduler.get_last_lr()[0]:.2e} {rate:.3f}s/it eta={(args.iters - step) * rate / 3600:.2f}h '
                            f'mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GB')
            if step % args.eval_period == 0 or step == args.iters:
                epe, bad1 = heldout_agreement(student, teacher, heldout, device)
                set_train_mode()
                logger.info(f'step {step}: held-out student-vs-teacher EPE={epe:.3f} bad1={bad1:.2f}%')
                writer.add_scalar('heldout/epe_vs_teacher', epe, step)
                writer.add_scalar('heldout/bad1_vs_teacher', bad1, step)
                save_checkpoint(student, student_cfg, args.output)
            if step >= args.iters:
                break

    logger.info(f'saved {args.output}')


if __name__ == '__main__':
    main()
