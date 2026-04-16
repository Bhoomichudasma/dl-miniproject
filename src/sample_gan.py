from __future__ import annotations

from pathlib import Path

import torch
from torchvision.utils import save_image

from src.config import CHECKPOINTS_DIR, GAN_NOISE_DIM
from src.gan_model import Generator


def get_gan_checkpoint_path(topic: str) -> Path:
    return CHECKPOINTS_DIR / f"gan_{topic}.pth"


def generate_gan_image(topic: str, checkpoint_path: Path | None, output_path: Path) -> Path:
    checkpoint = torch.load(checkpoint_path or get_gan_checkpoint_path(topic), map_location="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    generator = Generator(noise_dim=checkpoint.get("noise_dim", GAN_NOISE_DIM)).to(device)
    generator.load_state_dict(checkpoint["generator_state_dict"])
    generator.eval()

    noise = torch.randn(1, checkpoint.get("noise_dim", GAN_NOISE_DIM), 1, 1, device=device)
    with torch.no_grad():
        image = generator(noise).cpu().squeeze(0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(image, output_path, normalize=True)
    return output_path


def latest_gan_training_seconds(topic: str) -> float | None:
    checkpoint_path = get_gan_checkpoint_path(topic)
    if not checkpoint_path.exists():
        return None
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    return float(checkpoint.get("training_seconds")) if checkpoint.get("training_seconds") is not None else None
