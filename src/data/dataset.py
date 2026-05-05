from pathlib import Path
from typing import List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def default_transforms(image_size: int = 128) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


class AnomalyDataset(Dataset):
    """
    Flat image directory loader — used for the training split which contains
    only defect-free images. Label is fixed at construction time (0 = normal).

    Expected layout:
        root_dir/
            image_001.jpg
            image_002.png
            ...
    """

    def __init__(
        self,
        root_dir: str,
        transform: Optional[transforms.Compose] = None,
        label: int = 0,
    ):
        self.root = Path(root_dir)
        self.transform = transform or default_transforms()
        self.label = label
        self.paths: List[Path] = sorted(
            p for p in self.root.rglob("*") if p.suffix.lower() in VALID_EXTENSIONS
        )
        if not self.paths:
            raise FileNotFoundError(f"No images found under {self.root}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), self.label


class TestDataset(Dataset):
    """
    Loads the test split, which has separate good/ and defect/ subdirectories.
    Any subdir named 'good' gets label 0; everything else gets label 1.

    Expected layout:
        test_root/
            good/
            defect/   (or any name other than 'good')
    """

    def __init__(self, test_root: str, transform: Optional[transforms.Compose] = None):
        self.transform = transform or default_transforms()
        self.samples: List[Tuple[Path, int]] = []

        for subdir in sorted(Path(test_root).iterdir()):
            if not subdir.is_dir():
                continue
            label = 0 if subdir.name.lower() == "good" else 1
            for p in sorted(subdir.rglob("*")):
                if p.suffix.lower() in VALID_EXTENSIONS:
                    self.samples.append((p, label))

        if not self.samples:
            raise FileNotFoundError(f"No images found under {test_root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label
