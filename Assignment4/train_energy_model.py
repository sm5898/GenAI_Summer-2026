"""Train an Energy-Based Model (EBM) on CIFAR-10.

An EBM doesn't directly output images. Instead it learns a scalar "energy"
function that should be LOW for real images and HIGH for anything else.
We train it with contrastive divergence: at every step we push down the
energy of real images and push up the energy of "negative" samples that
the model itself generates via Langevin dynamics (SGLD). Over time this
carves out low-energy regions of image space that correspond to plausible
CIFAR-10 images, which is what lets us later generate new images by
running SGLD from random noise.

Usage:
    python Assignment4/train_energy_model.py --epochs 15
"""

import argparse
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from Assignment4.models.energy_model import EnergyModel, ReplayBuffer, sample_langevin

# Reuse the repo's shared dataset cache (same folder train_cifar10.py uses)
# and keep this assignment's checkpoints self-contained under Assignment4/.
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "models" / "energy_model.pt"

IMAGE_SHAPE = (3, 32, 32)


def parse_args():
    parser = argparse.ArgumentParser(description="Train an EBM on CIFAR-10 with SGLD.")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate.")
    parser.add_argument("--sgld-steps", type=int, default=60, help="Langevin steps per negative sample.")
    parser.add_argument("--sgld-step-size", type=float, default=10.0)
    parser.add_argument("--sgld-noise-scale", type=float, default=0.005)
    parser.add_argument("--reg-weight", type=float, default=1e-3, help="L2 penalty on energy magnitudes (stabilizes training).")
    parser.add_argument("--buffer-size", type=int, default=8192, help="Replay buffer capacity for persistent CD.")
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
    # [-1, 1] so it matches the range our Langevin sampler clamps to.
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
        shuffle=True,
        drop_last=True
    )

    # Step 3: build the energy model and optimizer.
    model = EnergyModel().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.0, 0.999))

    # Step 4: a replay buffer of negative samples lets SGLD keep refining
    # the same images across steps instead of restarting from scratch
    # every time, which makes training much more stable.
    replay_buffer = ReplayBuffer(args.buffer_size, IMAGE_SHAPE, device)

    for epoch in range(args.epochs):
        running_loss = 0.0

        for real_images, _ in train_loader:
            real_images = real_images.to(device)
            batch_size = real_images.size(0)

            # Step 5: draw a batch of negative samples to refine, either
            # from the replay buffer or fresh noise, then run SGLD to
            # pull them toward the model's current low-energy regions.
            buffer_idx, neg_init = replay_buffer.sample(batch_size)
            neg_samples = sample_langevin(
                model,
                neg_init,
                steps=args.sgld_steps,
                step_size=args.sgld_step_size,
                noise_scale=args.sgld_noise_scale
            )
            replay_buffer.update(buffer_idx, neg_samples)

            # Step 6: contrastive divergence loss. We want E(real) to be
            # low and E(negative) to be high, so we minimize
            # (E_real - E_neg). A small L2 penalty on both energies keeps
            # their magnitude from drifting off to +/- infinity, which is
            # a well-known failure mode of EBM training.
            optimizer.zero_grad()

            energy_real = model(real_images)
            energy_neg = model(neg_samples)

            cd_loss = energy_real.mean() - energy_neg.mean()
            reg_loss = args.reg_weight * (energy_real ** 2 + energy_neg ** 2).mean()
            loss = cd_loss + reg_loss

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/{args.epochs}, "
            f"Loss: {running_loss / len(train_loader):.4f}"
        )

    # Step 7: save the trained energy function's weights.
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)

    print("Training complete.")
    print(f"Model saved to {output_path}")


if __name__ == "__main__":
    main()
