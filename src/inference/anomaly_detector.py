import logging
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.models.autoencoder import AnomalyAutoencoder
from src.data.dataset import default_transforms

logger = logging.getLogger(__name__)


class AnomalyDetector:
    """
    Wraps a trained autoencoder for end-to-end inference.

    Handles preprocessing, reconstruction, per-image anomaly scoring, and
    optional threshold-based binary classification (normal vs. defect).
    """

    def __init__(
        self,
        model_path: str,
        image_size: int = 128,
        threshold: Optional[float] = None,
        device: Optional[str] = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.image_size = image_size
        self.threshold = threshold
        self.transform = default_transforms(image_size)
        self.model = self._load(model_path)

    def _load(self, path: str) -> AnomalyAutoencoder:
        ckpt = torch.load(path, map_location=self.device)
        model = AnomalyAutoencoder()
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(self.device).eval()
        logger.info(f"Loaded checkpoint from {path} (epoch {ckpt.get('epoch', '?')})")
        return model

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict(self, image: Image.Image) -> Dict:
        x = self._preprocess(image)
        recon = self.model(x)
        error_map = ((x - recon) ** 2).mean(dim=1, keepdim=True)
        score = float(error_map.mean())

        result = {
            "anomaly_score": round(score, 6),
            "error_map": error_map.squeeze().cpu().numpy(),
            "reconstruction": recon.squeeze().cpu(),
            "original": x.squeeze().cpu(),
        }
        if self.threshold is not None:
            result["is_anomaly"] = score > self.threshold

        return result

    def compute_threshold(self, normal_loader: DataLoader, percentile: float = 95.0) -> float:
        """
        Derive a classification threshold from reconstruction errors on a held-out
        normal set. Using a high percentile means the bar is set by the worst-case
        normal images, which keeps false-positive rates low in practice.
        """
        scores: List[float] = []
        self.model.eval()

        with torch.no_grad():
            for imgs, _ in normal_loader:
                imgs = imgs.to(self.device)
                recon = self.model(imgs)
                per_image_error = ((imgs - recon) ** 2).mean(dim=[1, 2, 3])
                scores.extend(per_image_error.cpu().tolist())

        self.threshold = float(np.percentile(scores, percentile))
        logger.info(
            f"Threshold set to {self.threshold:.6f} "
            f"(p{percentile} over {len(scores)} normal samples)"
        )
        return self.threshold
