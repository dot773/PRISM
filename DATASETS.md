# Dataset Layouts

Only the directory levels consumed by the loaders are shown.

## GenImage

```text
GenImage/
  stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/
    train/{0_real,1_fake}/
    val/{0_real,1_fake}/
  stable_diffusion_v_1_5/imagenet_ai_0424_sdv5/val/{0_real,1_fake}/
  Midjourney/imagenet_midjourney/val/{0_real,1_fake}/
  ADM/imagenet_ai_0508_adm/val/{0_real,1_fake}/
  GLIDE/imagenet_glide/val/{0_real,1_fake}/
  Wukong/imagenet_ai_0424_wukong/val/{0_real,1_fake}/
  VQDM/imagenet_ai_0419_vqdm/val/{0_real,1_fake}/
  BigGAN/imagenet_ai_0419_biggan/val/{0_real,1_fake}/
```

## Ojha/UFD

```text
progan/
  train/[progan/]<category>/{0_real,1_fake}/
  val/progan/<category>/
CNN_synth_testset/
  progan/<category>/0_real/
UniversalFakeDetect_test/
  <generator>/{0_real,1_fake}/
```

The expected UFD generator names are declared in
`data_loading.py::OJHA_DIFFUSION_TESTS`.

## DRCT-2M

```text
DRCT-2M/
  images/<condition>/val2017/
DR/MSCOCO/
  <reconstruction-condition>/val2017/
MSCOCO/
  val2017/
```

For DRCT, pass the real-image directory explicitly with `--coco_val_root`.
Fake and real images are paired by filename stem.

## DRCT-19 source split (training)

```text
drct_train_full/
  0_real/             -> MSCOCO train2017
  1_fake/sd14/        -> DRCT-2M/images/stable-diffusion-v1-4/train2017
  1_fake/sd_inpaint/  -> DRCT-2M/images/stable-diffusion-inpainting/train2017
  1_fake/fake_rec/    -> DRCT-2M/fake_rec_images/stable-diffusion-v1-4/train2017
drct_val_full/
  0_real/ 1_fake/     -> held-out source images with the same structure
```
