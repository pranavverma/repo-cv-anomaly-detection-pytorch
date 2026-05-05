import logging
import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from src.models.autoencoder import AnomalyAutoencoder

logger = logging.getLogger(__name__)


class EarlyStopping:
    def __init__(self, patience: int = 15, min_delta: float = 1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.strikes = 0

    def step(self, loss: float) -> bool:
        if loss < self.best - self.min_delta:
            self.best = loss
            self.strikes = 0
        else:
            self.strikes += 1
        return self.strikes >= self.patience


class Trainer:
    def __init__(
        self,
        model: AnomalyAutoencoder,
        train_loader: DataLoader,
        val_loader: DataLoader,
        lr: float = 2e-4,
        weight_decay: float = 1e-5,
        checkpoint_dir: str = "checkpoints",
        device: Optional[str] = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = nn.MSELoss()
        self.optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = ReduceLROnPlateau(self.optimizer, patience=5, factor=0.5, verbose=False)
        self.early_stopping = EarlyStopping()
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_val_loss = float("inf")
        logger.info(f"Training on {self.device}")

    def _run_epoch(self, loader: DataLoader, train: bool) -> float:
        self.model.train(train)
        total = 0.0
        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for imgs, _ in loader:
                imgs = imgs.to(self.device)
                recon = self.model(imgs)
                loss = self.criterion(recon, imgs)
                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                total += loss.item()
        return total / len(loader)

    def _save(self, epoch: int, val_loss: float, tag: str) -> None:
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "val_loss": val_loss,
            },
            self.checkpoint_dir / f"{tag}_model.pth",
        )

    def fit(self, epochs: int, log_interval: int = 10) -> Dict:
        history: Dict = {"train_loss": [], "val_loss": []}

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_loss = self._run_epoch(self.train_loader, train=True)
            val_loss = self._run_epoch(self.val_loader, train=False)
            elapsed = time.time() - t0

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            self.scheduler.step(val_loss)

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self._save(epoch, val_loss, "best")

            if epoch % log_interval == 0 or epoch == 1:
                logger.info(
                    f"epoch {epoch:4d}/{epochs}  "
                    f"train={train_loss:.5f}  val={val_loss:.5f}  "
                    f"time={elapsed:.1f}s"
                )

            if self.early_stopping.step(val_loss):
                logger.info(f"Early stopping at epoch {epoch}")
                break

        self._save(epoch, val_loss, "last")
        return history
