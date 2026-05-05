"""
Generates a small synthetic dataset so you can run the full pipeline
without downloading an external dataset first.

Normal images   — uniform gray texture with mild Gaussian noise.
Defect images   — same texture with either bright scratches or dark blobs.
"""

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _noisy_base(size: int) -> np.ndarray:
    value = random.randint(130, 175)
    base = np.full((size, size, 3), value, dtype=np.float32)
    # add a faint linear gradient to give the texture some structure
    gradient = np.linspace(0, 18, size, dtype=np.float32).reshape(1, -1, 1)
    base += gradient
    base += np.random.normal(0, 7, base.shape)
    return np.clip(base, 0, 255).astype(np.uint8)


def make_normal(size: int) -> Image.Image:
    return Image.fromarray(_noisy_base(size), "RGB")


def make_scratch(size: int) -> Image.Image:
    img = Image.fromarray(_noisy_base(size), "RGB")
    draw = ImageDraw.Draw(img)
    for _ in range(random.randint(1, 3)):
        x0, y0 = random.randint(10, size - 10), random.randint(10, size - 10)
        x1 = x0 + random.randint(-70, 70)
        y1 = y0 + random.randint(20, 90)
        draw.line([(x0, y0), (x1, y1)], fill=(210, 35, 35), width=random.randint(2, 5))
    return img


def make_blob(size: int) -> Image.Image:
    img = Image.fromarray(_noisy_base(size), "RGB")
    draw = ImageDraw.Draw(img)
    for _ in range(random.randint(1, 4)):
        cx, cy = random.randint(15, size - 15), random.randint(15, size - 15)
        r = random.randint(6, 22)
        fill = (25, 25, 25) if random.random() < 0.5 else (215, 195, 40)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill)
    return img


def write_split(out_dir: Path, generator, count: int, size: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        generator(size).save(out_dir / f"{i:04d}.png")
    print(f"  {count} images → {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic anomaly dataset")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--train-size", type=int, default=400)
    parser.add_argument("--test-normal", type=int, default=60)
    parser.add_argument("--test-defect", type=int, default=60)
    parser.add_argument("--image-size", type=int, default=256)
    args = parser.parse_args()

    root = Path(args.output_dir)
    defect_gen = lambda s: random.choice([make_scratch, make_blob])(s)  # noqa: E731

    print("Generating dataset…")
    write_split(root / "train" / "good", make_normal, args.train_size, args.image_size)
    write_split(root / "test" / "good", make_normal, args.test_normal, args.image_size)
    write_split(root / "test" / "defect", defect_gen, args.test_defect, args.image_size)
    print("\nDone. Next step: python scripts/train.py")


if __name__ == "__main__":
    main()
