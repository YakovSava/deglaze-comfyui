from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

from unglaze.downloader import Method, resolve_upscale, resolve_vae
from unglaze.processor import run_upscale, run_vae_loop


def _comfy_to_pil(tensor: torch.Tensor) -> Image.Image:
    arr = (tensor.squeeze(0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _pil_to_comfy(image: Image.Image) -> torch.Tensor:
    arr = np.array(image.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


class UnglazeVAENode:
    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "image": ("IMAGE",),
                "method": (
                    [
                        Method.SDXL_VAE.value,
                        Method.FLUX_VAE.value,
                        Method.ILLUSTRIOUS_VAE.value,
                        Method.SD15_VAE.value,
                        Method.SD35_VAE.value,
                    ],
                ),
                "loops": ("INT", {"default": 3, "min": 1, "max": 10, "step": 1}),
                "device": (["auto", "cuda", "cpu", "mps"],),
            },
            "optional": {
                "model_source": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"
    CATEGORY = "image/preprocessing"

    def run(
        self,
        image: torch.Tensor,
        method: str,
        loops: int,
        device: str,
        model_source: Optional[str] = None,
    ) -> tuple[torch.Tensor]:
        resolved_method = Method(method)
        resolved_device = _resolve_device(device)
        custom_source = model_source if model_source else None
        model_path = resolve_vae(resolved_method, custom_source)

        pil_image = _comfy_to_pil(image)
        result = run_vae_loop(pil_image, model_path, loops, resolved_device)
        return (_pil_to_comfy(result),)


class UnglazeUpscaleNode:
    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "image": ("IMAGE",),
                "device": (["auto", "cuda", "cpu", "mps"],),
            },
            "optional": {
                "model_source": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"
    CATEGORY = "image/preprocessing"

    def run(
        self,
        image: torch.Tensor,
        device: str,
        model_source: Optional[str] = None,
    ) -> tuple[torch.Tensor]:
        resolved_device = _resolve_device(device)
        custom_source = model_source if model_source else None
        model_path = resolve_upscale(custom_source)

        pil_image = _comfy_to_pil(image)
        result = run_upscale(pil_image, model_path, resolved_device)
        return (_pil_to_comfy(result),)


class UnglazeBatchSaveNode:
    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "image": ("IMAGE",),
                "output_dir": ("STRING", {"default": "/tmp/dataset"}),
                "filename_prefix": ("STRING", {"default": "img"}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = "image/preprocessing"

    def run(
        self,
        image: torch.Tensor,
        output_dir: str,
        filename_prefix: str,
    ) -> dict:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        existing = sorted(out_path.glob(f"{filename_prefix}_*.png"))
        index = len(existing)

        pil_image = _comfy_to_pil(image)
        save_path = out_path / f"{filename_prefix}_{index:05d}.png"
        pil_image.save(save_path, format="PNG")

        return {"ui": {"images": [str(save_path)]}, "result": (image,)}


NODE_CLASS_MAPPINGS: dict[str, type] = {
    "UnglazeVAE": UnglazeVAENode,
    "UnglazeUpscale": UnglazeUpscaleNode,
    "UnglazeBatchSave": UnglazeBatchSaveNode,
}

NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = {
    "UnglazeVAE": "Unglaze (VAE)",
    "UnglazeUpscale": "Unglaze (Upscale 4x)",
    "UnglazeBatchSave": "Unglaze Batch Save",
}