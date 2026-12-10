# Morph-VTON: Morphology-aware Virtual Try-On

This repository contains the implementation of Morph-VTON, a virtual try-on method focused on body-shape adaptation.


## Environment

stall the dependencies first:
```
python -m pip install -r requirements.txt
```

## Weights and Data

First download [SDXL 1.0 base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) and [SDXL 1.0 inpainting 0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1), and obtain the compatible SDXL VAE fp16-fix weights. Follow each model's license. Keep the Diffusers directories intact:

```text
pretrained_models/
├── stable-diffusion-xl-1.0-inpainting-0.1/
│   ├── unet/  text_encoder/  text_encoder_2/
│   ├── tokenizer/  tokenizer_2/  scheduler/
├── stable-diffusion-xl-base-1.0/
│   └── unet/
└── sdxl-vae-fp16-fix/
```

### VITON-HD

Download [VITON-HD](https://github.com/shadow2496/VITON-HD) under its dataset terms. The current processed layout is:

```text
data/vitonhd/
├── train_pairs.txt  train_gpt4o.json
├── test_pairs.txt   test_unpairs.txt   test_gpt4o.json
├── train/
│   ├── image/  cloth/  cloth-mask/  agnostic-mask/
│   └── depth/  normal/
├── test_fine/
│   ├── image/  cloth/  image-densepose/  agnostic-mask/
│   └── depth/  normal/
└── test_coarse/
    └── agnostic-mask/
```

Depth and normal maps also require preprocessing. See [the geometry preparation guide](preprocess/depth_normal/README.md) for SMPL extraction/refinement/rendering and for validating externally obtained NPZ files. Geometry map generation relies on SMPL parameters produced by HMR 2.0. Please obtain the code and weights from [HMR 2.0](https://github.com/shubham-goel/4D-Humans) to generate the corresponding SMPL parameter files and comply with its official license.

For an existing refined or externally obtained SMPL NPZ directory, check the renderer's input contract first, then generate geometry maps in a separate output directory:

```bash
python preprocess/depth_normal/validate_npz.py --npz_dir /path/to/refined/npz
python preprocess/depth_normal/prepare.py --mode render \
  --refined_npz_dir /path/to/refined/npz \
  --myvton_root /path/to/compatible/hmr2_tooling \
  --work_dir /path/to/geometry_work \
  --output_dir /path/to/geometry_output
```

## Inference

The commands below are **single-GPU** commands.

### VITON-HD 

```bash
CUDA_VISIBLE_DEVICES=0 python inference_vitonhd.py \
  --config configs/morph_vton_vitonhd.yaml \
  --hgsi_checkpoint /path/to/hgsi.pt \
  --use_depth_normal_adapter \
  --depth_normal_adapter_checkpoint /path/to/mma.pth \
  --depth_normal_adapter_scale 0.5 \
  --pair_type unpaired \
  --num_samples 1 \
  --steps 30 \
  --run_name unpaired_demo
```

## Training and Evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/morph_vton_vitonhd.yaml \
  --mode full \
  --output_dir outputs/train_full \
  --epochs n
```

## metrics

```
 evaluation_final.py --pred_dir <generated_images> --gt_dir <ground_truth_images> --img_h 1024 --img_w 768 --pair_type paired 
```

The script computes SSIM, LPIPS, FID, and KID.