# unglaze-nodes

ComfyUI custom nodes for removing [Glaze](https://glaze.cs.uchicago.edu/) adversarial noise from images before LoRA dataset preparation.

Wraps the [unglaze](https://github.com/YakovSava/deglaze#) library.

## Nodes

| Node | Description |
|---|---|
| **Unglaze (VAE)** | VAE encode-decode loop. Strips high-frequency adversarial perturbations. |
| **Unglaze (Upscale 4x)** | 4× super-resolution via Real-ESRGAN. Also smooths adversarial artifacts. |
| **Unglaze Batch Save** | Saves processed images to a directory with sequential numbering, ready for training. |

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/YakovSava/deglaze-comfyui
pip install unglaze
```

## Typical workflow

```
Load Image Batch → Unglaze (VAE) → Unglaze Batch Save → /dataset/
```

After saving, point your LoRA trainer (kohya_ss, SimpleTuner, OneTrainer) at the output directory.

## Parameters

**Unglaze (VAE)**

| Parameter | Default | Description |
|---|---|---|
| `method` | — | VAE backend: `sdxl_vae`, `flux_vae`, `illustrious_vae`, `sd15_vae`, `sd35_vae` |
| `loops` | `3` | Encode-decode iterations. More loops = stronger removal, more softening. |
| `device` | `auto` | `auto`, `cuda`, `cpu`, `mps` |
| `model_source` | *(optional)* | Local path or URL to a custom model. Downloads the default when empty. |

**Unglaze (Upscale 4x)**

| Parameter | Default | Description |
|---|---|---|
| `device` | `auto` | `auto`, `cuda`, `cpu`, `mps` |
| `model_source` | *(optional)* | Local path or URL to a custom model. |

**Unglaze Batch Save**

| Parameter | Default | Description |
|---|---|---|
| `output_dir` | `/tmp/dataset` | Directory to save images into. Created if it doesn't exist. |
| `filename_prefix` | `img` | Filename prefix. Files are saved as `prefix_00000.png`, `prefix_00001.png`, … |

## Notes

- Models are cached in `~/.cache/unglaze/` after the first download.
- `sd35_vae` requires accepting the user agreement at [stabilityai/stable-diffusion-3.5-large](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) and running `huggingface-cli login` before use.
- These nodes handle preprocessing only. LoRA training happens outside ComfyUI.