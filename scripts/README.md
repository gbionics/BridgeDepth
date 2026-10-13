# ViT-S scripts

These scripts produce and evaluate the ViT-S option described in the [main README](../README.md#faster-inference-with-vit-s). Run them from the repository root.

Data: the Sintel stereo training set ([download](https://files.is.tue.mpg.de/jwulff/sintel/MPI-Sintel-stereo-training-20150305.zip)) unzipped in `datasets/SintelStereo`, and ETH3D / Middlebury as in the [dataset guide](../bridgedepth/dataloader/README.md). The Sintel scenes `bamboo_2` and `market_6` are held out for validation.

## `vits_variant.py`: fit the feature adapter
Fits by ridge regression, on 600 Sintel frames, the linear map from ViT-S to ViT-L monocular features (4x4 patches) used by `BridgeDepth.from_pretrained(..., encoder='vits')`. Writes `bridgedepth/adapters/vits_to_vitl.pth` in about 2 minutes on one GPU.
```bash
python scripts/vits_variant.py --check-vitl   # sanity check: fitting ViT-L -> ViT-L must give the identity
python scripts/vits_variant.py
```

## `distill_vits.py`: optional distillation
Starts from ViT-S with the adapter, then trains the adapter, the alignment blocks and the output heads to reproduce the ViT-L model's disparity on Sintel crops. Ground truth is not used. On `rvc_pretrain`, 15k steps (about 2 h, 18 GB GPU memory) gave no reliable gain over the adapter alone, so the adapter alone is the default.
```bash
python scripts/distill_vits.py --teacher rvc_pretrain --iters 15000 --output checkpoints/bridge_rvc_pretrain_vits_distill.pth
```

## `bench_backbones.py`: compare encoders
Evaluates models on ETH3D and Middlebury-Q/H: disparity errors, metric depth from each scene's `calib.txt`, and agreement with the reference model. It also times each model at three resolutions and saves side-by-side disparity images. Models are given as `name=checkpoint[@encoder]`.
```bash
python scripts/bench_backbones.py --models vitl=rvc_pretrain vits=rvc_pretrain@vits --out bench_out
```
Results go to `bench_out/report.md`, `results.json` and `vis/`. On a laptop, check the GPU power limit (`nvidia-smi -q -d POWER`) before timing: it changes with the power supply.
