import base64
from io import BytesIO

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

_inv_normalize = transforms.Normalize(
    mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
    std=[1 / 0.229, 1 / 0.224, 1 / 0.225],
)


def tensor_to_uint8(t: torch.Tensor) -> np.ndarray:
    """CHW normalized tensor → HWC uint8 numpy array."""
    img = _inv_normalize(t).clamp(0, 1)
    return (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def build_heatmap(error_map: np.ndarray, original: torch.Tensor, alpha: float = 0.5) -> np.ndarray:
    """
    Overlay a Jet colormap on the original image so that high-error regions
    (likely defects) show in red/yellow and low-error regions show in blue.
    """
    orig_bgr = cv2.cvtColor(tensor_to_uint8(original), cv2.COLOR_RGB2BGR)

    # normalize error to [0, 255] before colormap
    normed = (error_map - error_map.min()) / (error_map.max() - error_map.min() + 1e-8)
    heat = cv2.applyColorMap((normed * 255).astype(np.uint8), cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(orig_bgr, 1 - alpha, heat, alpha, 0)
    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)


def encode_image_base64(image: np.ndarray) -> str:
    buf = BytesIO()
    Image.fromarray(image.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def save_comparison(
    original: torch.Tensor,
    reconstruction: torch.Tensor,
    error_map: np.ndarray,
    save_path: str,
) -> None:
    """Side-by-side: original | reconstruction | anomaly heatmap."""
    panel = np.concatenate([
        tensor_to_uint8(original),
        tensor_to_uint8(reconstruction),
        build_heatmap(error_map, original),
    ], axis=1)
    Image.fromarray(panel).save(save_path)
