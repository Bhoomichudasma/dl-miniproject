from __future__ import annotations

import argparse
import time

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from src.config import CHECKPOINTS_DIR, DATASET_DIR, GAN_NOISE_DIM, IMAGE_SIZE, OUTPUTS_DIR, TOPICS
from src.data_utils import ImageFolderDataset, generate_synthetic_dataset, has_images
from src.gan_model import build_models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a simple DCGAN on educational images")
    parser.add_argument("--topic", choices=TOPICS, default="plant_cell")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=5)
    return parser.parse_args()


def train() -> None:
    args = parse_args()
    dataset_dir = DATASET_DIR / args.topic
    if not dataset_dir.exists() or not has_images(dataset_dir):
        print(f"No images found in {dataset_dir}. Creating a small synthetic fallback dataset.")
        generate_synthetic_dataset(dataset_dir, args.topic, count=80, image_size=IMAGE_SIZE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = ImageFolderDataset(dataset_dir, image_size=IMAGE_SIZE)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    generator, discriminator = build_models(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))

    fixed_noise = torch.randn(16, GAN_NOISE_DIM, 1, 1, device=device)
    start_time = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        progress = tqdm(dataloader, desc=f"Epoch {epoch}/{args.epochs}")
        for real_images in progress:
            real_images = real_images.to(device)
            batch_size = real_images.size(0)

            real_labels = torch.ones(batch_size, device=device)
            fake_labels = torch.zeros(batch_size, device=device)

            # Train discriminator
            discriminator.zero_grad(set_to_none=True)
            real_output = discriminator(real_images)
            real_loss = criterion(real_output, real_labels)

            noise = torch.randn(batch_size, GAN_NOISE_DIM, 1, 1, device=device)
            fake_images = generator(noise)
            fake_output = discriminator(fake_images.detach())
            fake_loss = criterion(fake_output, fake_labels)
            discriminator_loss = real_loss + fake_loss
            discriminator_loss.backward()
            optimizer_d.step()

            # Train generator
            generator.zero_grad(set_to_none=True)
            fake_output_for_generator = discriminator(fake_images)
            generator_loss = criterion(fake_output_for_generator, real_labels)
            generator_loss.backward()
            optimizer_g.step()

            progress.set_postfix(
                d_loss=f"{discriminator_loss.item():.4f}",
                g_loss=f"{generator_loss.item():.4f}",
            )

        if epoch % args.save_every == 0 or epoch == args.epochs:
            with torch.no_grad():
                sample_images = generator(fixed_noise).detach().cpu()
            sample_path = OUTPUTS_DIR / "gan_samples" / f"{args.topic}_epoch_{epoch}.png"
            sample_path.parent.mkdir(parents=True, exist_ok=True)
            save_image(sample_images, sample_path, nrow=4, normalize=True)

    training_seconds = time.perf_counter() - start_time
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = CHECKPOINTS_DIR / f"gan_{args.topic}.pth"
    torch.save(
        {
            "topic": args.topic,
            "generator_state_dict": generator.state_dict(),
            "training_seconds": training_seconds,
            "image_size": IMAGE_SIZE,
            "noise_dim": GAN_NOISE_DIM,
        },
        checkpoint_path,
    )
    print(f"Saved checkpoint to {checkpoint_path}")
    print(f"Training time: {training_seconds:.2f} seconds")


if __name__ == "__main__":
    train()
