# PRISM: Anonymous Code Submission

This package contains the source code needed to train and evaluate PRISM as
described in the accompanying paper. It excludes datasets, checkpoints,
generated results, and logs.

## Contents

- `main_ddp.py`: distributed source training (paper configuration).
- `main.py`: single-node source training with the same update size.
- `test_tta.py`: evaluation without adaptation and with TT-FA.
- `data_loading.py`: GenImage, UniversalFakeDetect, and DRCT-19 test loaders.
- `data_loading_original.py`: source train/validation sets for `main_ddp.py`.
- `networks/`: model (`model_engine.py`), prompt flows (`Bayes.py`, `PFL.py`),
  FAA (`faa.py`), the fixed DCT ranking of the contrastive term
  (`DCT_score.py`), TT-FA (`tta.py`), and test-time perturbations
  (`perturbations.py`).
- `clip/`, `loralib/`: bundled adaptations of public CLIP and LoRA code.
- `scripts/`: commands that reproduce the paper configuration.

## Environment

Python 3.11, PyTorch 2.8, and CUDA GPUs (the paper uses four NVIDIA H20).

```bash
python -m pip install -r requirements.txt
```

The CLIP ViT-L/14 backbone is loaded by name and cached under the standard
user cache. Place `ViT-L-14.pt` in the CLIP cache to avoid a download.

## Dataset paths

Set `PRISM_DATA_ROOT` to a directory containing the datasets:

```bash
export PRISM_DATA_ROOT=/path/to/datasets
```

Individual locations can be overridden:

| Variable | Default under `PRISM_DATA_ROOT` |
| --- | --- |
| `PRISM_GENIMAGE_ROOT` | `GenImage` |
| `PRISM_PROGAN_ROOT` | `progan` |
| `PRISM_CNN_SYNTH_ROOT` | `CNN_synth_testset` |
| `PRISM_UFD_ROOT` | `UniversalFakeDetect_test` |
| `PRISM_DRCT_ROOT` | `DRCT-2M` |
| `PRISM_DR_ROOT` | `DR/MSCOCO` |
| `PRISM_DRCT_FULL_TRAIN_ROOT` | `drct_train_full` |
| `PRISM_DRCT_FULL_VAL_ROOT` | `drct_val_full` |

See `DATASETS.md` for the directory layouts.

## Source training

One checkpoint is trained per benchmark on its source split: GenImage on
SD v1.4 (`genimage`), UniversalFakeDetect on ProGAN (`ojha`), and DRCT-19 on
the DRCT training recipe (`drct_full`).

```bash
bash scripts/train_ddp.sh genimage   # or: ojha, drct_full
```

Paper configuration (defaults in `options.py`):

| Item | Value |
| --- | --- |
| Backbone | CLIP ViT-L/14, frozen; rank-4 LoRA (alpha 0.5) on q/k/v of blocks 12-23 |
| Prompt banks / spans S, P, R, F | 2 / 3, 7, 10, 10 tokens |
| Planar transformations per flow / flow draws at inference | 10 / 10 |
| Loss weights rec, KL, con, ort | 0.5, 1e-3, 0.5, 1 |
| FAA | 6 DCT bands, weights 2^g, T_f init 20, fusion logit init -2 |
| Optimizer | Adam (0.9, 0.999), constant lr 4e-4, 3 epochs |
| Batch | 48 per GPU x 4 GPUs x 2 accumulation steps = 384 images per update |
| Augmentation | resize to 256 if smaller, random 224 crop, horizontal flip |
| Seed | 1029 |

The checkpoint of the last epoch is used for all results
(`*_PRISM_final_*.pt`). Target data are never loaded during training; the
source validation split is evaluated for monitoring only.
`scripts/train_genimage.sh` reproduces the same 384-image update on a single
GPU (48 images x 8 accumulation steps).

## Evaluation

```bash
bash scripts/evaluate.sh checkpoints/genimage.pt genimage
bash scripts/evaluate.sh checkpoints/ojha.pt ojha
COCO_VAL_ROOT=/path/to/coco/val2017 \
  bash scripts/evaluate.sh checkpoints/drct.pt drct_full   # all 19 conditions
```

Inference is label-free: no target label enters the adaptation objective or
the gate, and labels are read only to compute the accuracy metric.

The script first reports the checkpoint without adaptation (FAA only) and
then the full PRISM (FAA + TT-FA) with the paper configuration:

| Item | Value |
| --- | --- |
| Batch size B | 8 |
| Order | canonical condition order, no shuffling; each condition's file list stores its real images before its fake ones |
| Gate | adapt iff mean_i max_c p_i(c) < tau = 0.65 |
| Views V / selected views k | 4 (original + 3 augmentations) / 2 |
| TT-FA augmentation | horizontal flip (p=0.5), random resized crop (scale 0.8-1), color jitter (brightness, contrast 0.1) |
| Updates | 3 Adam steps, lr 5e-7, lambda_m = 0.5 |
| Adapted variables | Private-flow amortization maps + Shared/Real/Fake flow states (9 tensors, 11,821,834 scalars) |
| Restoration | all adapted state is restored after every batch |
| Seed | 1029 |

Results, per-set manifests, and optional telemetry are written under
`results/`.

### Additional analyses

- Component study (Fig. 3): train and evaluate the probabilistic prompt-flow
  baseline with `USE_FAA=0`, e.g. `USE_FAA=0 bash scripts/train_ddp.sh genimage`
  and `USE_FAA=0 bash scripts/evaluate.sh checkpoints/base.pt genimage`. This
  run differs from the default one only in FAA: FAA adds two scalars
  initialized to constants and consumes no random numbers, so all other
  initial weights, the data order, and every other setting are identical.
  The evaluation script reports Baseline and TT-FA only for this checkpoint,
  and FAA only and PRISM for the default one.

- Confidence gate (Tab. 5): vary `--confidence_threshold`, or pass
  `--adaptation_policy always`; `--log_adaptation` records per-batch gate
  decisions, adaptation time, and peak memory.
- Robustness (Fig. 4): `--perturbation jpeg --perturb_param {95,90,75,50}` or
  `--perturbation blur --perturb_param {1,2,3,4}`. Perturbations are applied
  at the original resolution before resizing and cropping.
