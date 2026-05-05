"""
Evaluate a trained model on the test split.

Reports AUROC, average precision, and best-threshold F1.
Use --save-examples to write side-by-side comparison images for
visual inspection of what the model gets right and wrong.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --save-examples --output-dir outputs/eval
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.anomaly_detector import AnomalyDetector
from src.data.dataset import TestDataset, default_transforms
from src.utils.metrics import (
    compute_auroc,
    compute_average_precision,
    find_best_threshold,
    confusion_matrix_values,
)
from src.utils.visualization import save_comparison

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--save-examples", action="store_true")
    parser.add_argument("--output-dir", default="outputs/eval")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    detector = AnomalyDetector(
        model_path=cfg["api"]["model_path"],
        image_size=cfg["model"]["image_size"],
    )

    test_ds = TestDataset(
        cfg["data"]["test_dir"],
        transform=default_transforms(cfg["model"]["image_size"]),
    )
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    scores, labels = [], []
    saved = []

    for idx, (img_tensor, label) in enumerate(test_loader):
        img = img_tensor.squeeze(0).to(detector.device)
        with torch.no_grad():
            recon = detector.model(img.unsqueeze(0))
            score = float(((img.unsqueeze(0) - recon) ** 2).mean())

        scores.append(score)
        labels.append(int(label))

        if args.save_examples and idx < 20:
            emap = detector.model.reconstruction_error_map(img.unsqueeze(0))
            saved.append((img.cpu(), recon.squeeze().cpu(), emap.squeeze().cpu().numpy(), int(label)))

    auroc = compute_auroc(scores, labels)
    ap = compute_average_precision(scores, labels)
    thresh, f1 = find_best_threshold(scores, labels)
    cm = confusion_matrix_values(scores, labels, thresh)

    sep = "=" * 50
    logger.info(f"\n{sep}")
    logger.info(f"  AUROC              {auroc:.4f}")
    logger.info(f"  Avg Precision      {ap:.4f}")
    logger.info(f"  Best threshold     {thresh:.6f}")
    logger.info(f"  F1 at threshold    {f1:.4f}")
    logger.info(f"  Precision          {cm['precision']}")
    logger.info(f"  Recall             {cm['recall']}")
    logger.info(f"  Accuracy           {cm['accuracy']}")
    logger.info(f"{sep}\n")

    if args.save_examples:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        for i, (orig, recon, emap, lbl) in enumerate(saved):
            tag = "defect" if lbl else "normal"
            save_comparison(orig, recon, emap, str(out / f"{tag}_{i:03d}.png"))
        logger.info(f"Saved {len(saved)} comparison images to {args.output_dir}/")


if __name__ == "__main__":
    main()
