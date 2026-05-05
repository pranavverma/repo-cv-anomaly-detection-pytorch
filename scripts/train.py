"""
Train the anomaly detection autoencoder.

Reads all settings from config/config.yaml.
Expects images under data/train/good/ (only defect-free samples).
Checkpoints are saved to checkpoints/.

Usage:
    python scripts/train.py
    python scripts/train.py --config path/to/other_config.yaml
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml
import torch
from torch.utils.data import DataLoader, random_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.autoencoder import AnomalyAutoencoder
from src.data.dataset import AnomalyDataset, default_transforms
from src.training.trainer import Trainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    transform = default_transforms(cfg["model"]["image_size"])
    full_ds = AnomalyDataset(cfg["data"]["train_dir"], transform=transform)

    val_size = max(1, int(len(full_ds) * cfg["data"]["val_split"]))
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(full_ds, [train_size, val_size])

    num_workers = cfg["data"]["num_workers"]
    train_loader = DataLoader(
        train_ds, batch_size=cfg["training"]["batch_size"],
        shuffle=True, num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["training"]["batch_size"],
        shuffle=False, num_workers=num_workers, pin_memory=True,
    )

    logger.info(f"Dataset  train={len(train_ds)}  val={len(val_ds)}")

    model = AnomalyAutoencoder(
        in_channels=cfg["model"]["in_channels"],
        base_filters=cfg["model"]["base_filters"],
    )

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
        checkpoint_dir=cfg["training"]["checkpoint_dir"],
    )

    trainer.fit(
        epochs=cfg["training"]["epochs"],
        log_interval=cfg["training"]["log_interval"],
    )

    logger.info(f"Best validation loss: {trainer.best_val_loss:.6f}")
    logger.info("Checkpoint saved to checkpoints/best_model.pth")


if __name__ == "__main__":
    main()
