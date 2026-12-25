# Third-party notices

Camera Restore builds on these open-source projects and model weights. Nothing
here is bundled in the small installer except the tiny config files, prompt
embedding, face detector and app icon listed below; larger pieces are downloaded
by the setup wizard from their public sources.

## PiSA-SR

- Paper: *Pixel-level and Semantic-level Adjustable Super-resolution: A Dual-LoRA
  Approach* (CVPR 2025), Lingchen Sun et al.
- Code: https://github.com/csslc/PiSA-SR — the repository README states it is
  released under the Apache 2.0 license.
- Diffusers repack: https://huggingface.co/ndtran0101/pisa-sr-diffusers
  (`unet_full/diffusion_pytorch_model.safetensors`, 1,731,904,736 bytes,
  SHA-256 `06dd0ce5e7eb5882fe5f85f5862b47f8b60030b982009481e4b88efc0d6cd381`).
  The model card lists the license as `other` (CreativeML OpenRAIL++-M, inherited
  from the Stable Diffusion 2.1 base model it is built on).
- Model source for the original weights: the PiSA-SR GitHub repository.

## Stable Diffusion 2.1 base (UNet + VAE)

- https://huggingface.co/stabilityai/stable-diffusion-2-1-base
- Copyright Stability AI; CreativeML Open RAIL++-M license.
- The VAE config in `src/camera_restore/assets/vae/config.json` is distributed
  under the same license.
- VAE weights (fp16 safetensors, 167,335,342 bytes, SHA-256
  `3e4c08995484ee61270175e9e7a072b66a6e4eeb5f0c266667fe1f45b90daf9a`) are
  mirrored in this project's `models-v1` GitHub release for reliable,
  token-free downloads.

## YuNet face detector

- `face_detection_yunet_2023mar.onnx` (232,589 bytes, SHA-256
  `8f2383e4dd3cfbb4555ea8718107fc0423210dc964f9f4280604804ed2552fa4`)
- Source: OpenCV Zoo, https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
  (OpenCV Zoo is Apache 2.0 licensed).
- Original model: https://github.com/ShiqiYu/libfacedetection.train

## Python runtime and packages

Installed automatically by uv (https://github.com/astral-sh/uv, Apache 2.0 / MIT)
using Astral's standalone CPython 3.12 builds (Python Software Foundation
license). Packages installed in the runtime virtual environment:

- PyTorch — BSD-3-Clause
- Diffusers — Apache 2.0
- Hugging Face Hub — Apache 2.0
- Safetensors — Apache 2.0
- NumPy — BSD-3-Clause
- Pillow — HPND
- pillow-heif — BSD-3-Clause (bundles libheif, LGPL-3.0)
- OpenCV (opencv-python-headless) — Apache 2.0
- certifi — MPL-2.0
- PyInstaller (build-time only) — GPL-2.0 with bootloader exception

Each package's own license files in the runtime environment apply.
