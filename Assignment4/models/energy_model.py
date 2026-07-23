import torch
import torch.nn as nn


class EnergyModel(nn.Module):
    """A CNN that maps a 32x32 CIFAR-10 image to a single scalar energy.

    Low energy = model thinks the image is "real"/likely.
    High energy = model thinks the image is "fake"/unlikely.
    No BatchNorm is used: positive (real) and negative (sampled) batches
    are usually run through the network separately, so BatchNorm's running
    statistics would mix two very different distributions and destabilize
    training.
    """

    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),   # 32x32 -> 16x16
            nn.LeakyReLU(0.2),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),  # 16x16 -> 8x8
            nn.LeakyReLU(0.2),

            nn.Conv2d(256, 256, kernel_size=4, stride=2, padding=1),  # 8x8 -> 4x4
            nn.LeakyReLU(0.2),
        )

        self.fc = nn.Sequential(
            nn.Linear(256 * 4 * 4, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        x = self.conv(x)
        x = torch.flatten(x, start_dim=1)
        energy = self.fc(x)
        return energy.squeeze(-1)  # (batch,) instead of (batch, 1)


def sample_langevin(
    model,
    x_init,
    steps=60,
    step_size=10.0,
    noise_scale=0.005,
    clip_grad=0.03
):
    """Draw samples from the model's implied distribution via Stochastic
    Gradient Langevin Dynamics (SGLD).

    Intuition: repeatedly nudge the image a little bit *downhill* on the
    energy surface (so it becomes more "real" according to the model),
    while injecting a small amount of noise at every step so the sampler
    explores the distribution instead of collapsing to a single point.

    x_{t+1} = x_t - (step_size / 2) * dE/dx_t + noise_scale * N(0, I)
    """
    x = x_init.clone().detach()

    for _ in range(steps):
        x.requires_grad_(True)

        # Energy of the current batch of images, summed so autograd can
        # backprop a single scalar to get per-pixel gradients.
        energy = model(x).sum()
        grad = torch.autograd.grad(energy, x)[0]

        # Clipping the gradient keeps individual steps from exploding,
        # which is common early in training when the energy surface is
        # very sharp.
        grad = torch.clamp(grad, -clip_grad, clip_grad)

        with torch.no_grad():
            noise = torch.randn_like(x) * noise_scale
            x = x - step_size * grad + noise
            # Images are normalized to [-1, 1]; keep samples in range.
            x = x.clamp(-1.0, 1.0)

        x = x.detach()

    return x


class ReplayBuffer:
    """Stores previously generated negative samples so SGLD can continue
    refining them across training steps ("persistent" contrastive
    divergence) instead of always restarting from pure noise. This is the
    single biggest stabilizer for EBM training and is cheap to implement.
    """

    def __init__(self, capacity, image_shape, device):
        self.capacity = capacity
        self.device = device
        self.buffer = torch.rand(capacity, *image_shape, device=device) * 2 - 1

    def sample(self, batch_size, reinit_prob=0.05):
        idx = torch.randint(0, self.capacity, (batch_size,), device=self.device)
        samples = self.buffer[idx].clone()

        # Occasionally replace a sample with fresh noise so the sampler
        # keeps exploring instead of only refining a fixed set of images.
        reinit_mask = torch.rand(batch_size, device=self.device) < reinit_prob
        if reinit_mask.any():
            fresh = torch.rand(reinit_mask.sum(), *samples.shape[1:], device=self.device) * 2 - 1
            samples[reinit_mask] = fresh

        return idx, samples

    def update(self, idx, samples):
        self.buffer[idx] = samples.detach()
