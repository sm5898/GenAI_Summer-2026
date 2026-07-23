"""Train a DDPM-style diffusion model on CIFAR-10.

The model learns to predict the noise that was added to an image at a
random timestep t (the "epsilon-prediction" objective). Once trained, we
can generate new images by starting from pure Gaussian noise and running
the reverse process: repeatedly ask the model "what noise is in here?"
and subtract it out, one timestep at a time, until a clean image emerges.

Usage:
    python Assignment4/train_diffusion_model.py --epochs 15
"""

import argparse
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from Assignment4.models.diffusion_model import GaussianDiffusion, SimpleUNet

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "models" / "diffusion_model.pt"


def parse_args():
    parser = argparse.ArgumentParser(description="Train a DDPM-style diffusion model on CIFAR-10.")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4, help="Adam learning rate.")
    parser.add_argument("--timesteps", type=int, default=500, help="Number of diffusion steps (T).")
    parser.add_argument("--base-channels", type=int, default=64, help="UNet base channel width.")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--output", type=str, default=str(DEFAULT_CHECKPOINT))
    return parser.parse_args()


def main():
    args = parse_args()

    # Step 1: pick a device automatically so this script works the same on
    # a laptop CPU and a CUDA-enabled GPU box without any code changes.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Step 2: load CIFAR-10 at native 32x32 resolution, normalized to
    # [-1, 1], which is the standard input range for DDPM.
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    train_dataset = datasets.CIFAR10(
        root=args.data_dir,
        train=True,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True
    )

    # Step 3: build the noise-prediction UNet and the diffusion process
    # object that knows the noise schedule (betas/alphas) and how to turn
    # a clean image into a noised one at any timestep.
    model = SimpleUNet(base_channels=args.base_channels).to(device)
    diffusion = GaussianDiffusion(timesteps=args.timesteps, device=device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        running_loss = 0.0

        for images, _ in train_loader:
            images = images.to(device)
            batch_size = images.size(0)

            # Step 4: sample a random timestep per image in the batch, so
            # over the course of training the model sees every noise
            # level from "barely noised" to "pure noise".
            t = torch.randint(0, diffusion.timesteps, (batch_size,), device=device).long()

            # Step 5: compute the epsilon-prediction loss - corrupt the
            # image with noise at timestep t, and train the model to
            # predict that exact noise back out.
            optimizer.zero_grad()

            loss = diffusion.p_losses(model, images, t)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/{args.epochs}, "
            f"Loss: {running_loss / len(train_loader):.4f}"
        )

    # Step 6: save the trained noise-prediction network's weights.
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)

    print("Training complete.")
    print(f"Model saved to {output_path}")


if __name__ == "__main__":
    main()
