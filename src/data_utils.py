from __future__ import annotations

import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def count_images(root_dir: Path) -> int:
    return sum(1 for path in root_dir.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)


def _load_font(size: int = 12) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size=size)
    except Exception:
        return ImageFont.load_default()


def _draw_label(draw: ImageDraw.ImageDraw, text: str, position: tuple[int, int], fill: str = "black") -> None:
    draw.text(position, text, fill=fill, font=_load_font(10))


def _make_plant_cell(image: Image.Image, variant: int) -> None:
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((8, 8, 120, 120), radius=18, outline=(46, 125, 50), width=4, fill=(240, 255, 240))
    draw.ellipse((42, 40, 82, 80), fill=(255, 235, 59), outline=(170, 120, 0), width=2)
    draw.ellipse((18, 24, 34, 40), fill=(102, 187, 106))
    draw.ellipse((92, 24, 108, 40), fill=(102, 187, 106))
    draw.ellipse((22, 86, 40, 104), fill=(102, 187, 106))
    draw.ellipse((88, 84, 108, 104), fill=(102, 187, 106))
    for offset in range(3):
        x = 18 + offset * 32 + (variant % 5)
        draw.line((x, 12, x, 116), fill=(174, 213, 129), width=1)
    _draw_label(draw, "cell wall", (10, 112))
    _draw_label(draw, "nucleus", (45, 82))


def _make_solar_system(image: Image.Image, variant: int) -> None:
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 128, 128), fill=(12, 18, 38))
    draw.ellipse((44, 44, 84, 84), fill=(255, 193, 7))
    orbits = [(18, 18, 110, 110), (10, 10, 118, 118), (0, 0, 128, 128)]
    colors = [(33, 150, 243), (244, 67, 54), (156, 39, 176)]
    for idx, (orbit, color) in enumerate(zip(orbits, colors, strict=False)):
        draw.arc(orbit, start=0, end=360, fill=(90, 90, 120), width=1)
        angle = (variant * 47 + idx * 120) % 360
        radius = 46 + idx * 6
        x = 64 + radius * math.cos(math.radians(angle))
        y = 64 + radius * math.sin(math.radians(angle))
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
    _draw_label(draw, "sun", (56, 20), fill="black")


def _make_water_cycle(image: Image.Image, variant: int) -> None:
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 128, 128), fill=(235, 248, 255))
    draw.rectangle((0, 92, 128, 128), fill=(156, 204, 101))
    draw.ellipse((16, 14, 42, 30), fill=(245, 245, 245))
    draw.ellipse((28, 10, 56, 28), fill=(245, 245, 245))
    draw.ellipse((66, 14, 92, 30), fill=(245, 245, 245))
    draw.ellipse((78, 10, 106, 28), fill=(245, 245, 245))
    draw.ellipse((84, 20, 102, 38), fill=(255, 235, 59))
    draw.polygon([(24, 88), (34, 70), (44, 88)], fill=(33, 150, 243))
    draw.polygon([(58, 88), (68, 68), (78, 88)], fill=(33, 150, 243))
    draw.polygon([(92, 88), (102, 72), (112, 88)], fill=(33, 150, 243))
    for step in range(3):
        start_x = 24 + step * 36
        draw.arc((start_x, 36, start_x + 30, 78), start=220, end=320, fill=(3, 155, 229), width=2)
    _draw_label(draw, "evaporation", (4, 52))
    _draw_label(draw, "rain", (48, 104))


def _make_heart(image: Image.Image, variant: int) -> None:
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 128, 128), fill=(255, 245, 245))
    draw.polygon([(64, 112), (18, 66), (26, 34), (50, 24), (64, 40), (78, 24), (102, 34), (110, 66)], fill=(220, 20, 60))
    draw.ellipse((36, 24, 62, 50), fill=(240, 90, 110))
    draw.ellipse((66, 24, 92, 50), fill=(240, 90, 110))
    draw.line((64, 40, 64, 112), fill=(160, 0, 40), width=3)
    for idx in range(variant % 4 + 1):
        draw.line((18 + idx * 20, 70, 30 + idx * 20, 84), fill=(255, 183, 197), width=2)
    _draw_label(draw, "heart", (46, 114))


def generate_synthetic_dataset(root_dir: Path, topic: str, count: int = 80, image_size: int = 64) -> int:
    root_dir.mkdir(parents=True, exist_ok=True)
    generators = {
        "plant_cell": _make_plant_cell,
        "solar_system": _make_solar_system,
        "water_cycle": _make_water_cycle,
        "human_heart": _make_heart,
    }
    generator = generators.get(topic)
    if generator is None:
        raise ValueError(f"Unsupported topic: {topic}")

    for index in range(count):
        canvas = Image.new("RGB", (128, 128), "white")
        generator(canvas, index)
        image = canvas.resize((image_size, image_size), Image.Resampling.LANCZOS)
        image.save(root_dir / f"synthetic_{topic}_{index + 1:03d}.png")

    return count


class ImageFolderDataset(Dataset):
    def __init__(self, root_dir: Path, image_size: int = 64) -> None:
        self.root_dir = root_dir
        self.image_paths = [path for path in sorted(root_dir.rglob("*")) if path.suffix.lower() in IMAGE_EXTENSIONS]
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")
        return self.transform(image)


def has_images(root_dir: Path) -> bool:
    return any(path.suffix.lower() in IMAGE_EXTENSIONS for path in root_dir.rglob("*"))
