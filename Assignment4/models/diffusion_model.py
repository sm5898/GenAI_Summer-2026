import math

import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    """Turns an integer timestep t into a fixed-size vector using sine/cosine
    waves of different frequencies (the same trick used for positional
    encodings in Transformers). This lets the network tell "early, noisy"
    timesteps apart from "late, almost-clean" timesteps.
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2

        freqs = torch.exp(
            -math.log(10000) * torch.arange(half_dim, device=device) / (half_dim - 1)
        )
        args = t.float()[:, None] * freqs[None, :]

        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock(nn.Module):
    """Two conv layers with a residual (skip) connection, plus a timestep
    embedding that is added in between so the block can behave differently
    depending on how noisy the current input is.
    """

    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()

        self.block1 = nn.Sequential(
            nn.GroupNorm(8, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        )

        self.time_proj = nn.Linear(time_dim, out_channels)

        self.block2 = nn.Sequential(
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        )

        # If the channel count changes, the skip connection needs a 1x1
        # conv to match shapes before we can add it back.
        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x, t_emb):
        h = self.block1(x)
        h = h + self.time_proj(t_emb)[:, :, None, None]
        h = self.block2(h)
        return h + self.skip(x)


class SimpleUNet(nn.Module):
    """A small UNet noise-predictor for 32x32 CIFAR-10 images.

    Architecture (kept intentionally small so it trains on CPU):
      - one down-sampling stage (32x32 -> 16x16 -> 8x8)
      - a bottleneck at 8x8
      - one up-sampling stage mirroring the down path, with skip
        connections carrying detail across from the encoder
    No attention layers, unlike full DDPM UNets, to keep this lightweight.
    """

    def __init__(self, base_channels=64, time_dim=256):
        super().__init__()

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.in_conv = nn.Conv2d(3, base_channels, kernel_size=3, padding=1)

        # Encoder
        self.down1 = ResBlock(base_channels, base_channels, time_dim)
        self.down2 = ResBlock(base_channels, base_channels * 2, time_dim)
        self.pool = nn.AvgPool2d(2)

        # Bottleneck
        self.mid = ResBlock(base_channels * 2, base_channels * 2, time_dim)

        # Decoder (input channels = upsampled features + skip connection)
        self.up1 = ResBlock(base_channels * 2 + base_channels * 2, base_channels * 2, time_dim)
        self.up2 = ResBlock(base_channels * 2 + base_channels, base_channels, time_dim)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        self.out_conv = nn.Sequential(
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, 3, kernel_size=3, padding=1)
        )

    def forward(self, x, t):
        t_emb = self.time_mlp(t)

        x0 = self.in_conv(x)               # 32x32, base_channels

        d1 = self.down1(x0, t_emb)         # 32x32, base_channels
        d1_pooled = self.pool(d1)          # 16x16, base_channels

        d2 = self.down2(d1_pooled, t_emb)  # 16x16, base_channels*2
        d2_pooled = self.pool(d2)          # 8x8,  base_channels*2

        m = self.mid(d2_pooled, t_emb)     # 8x8,  base_channels*2

        u1 = self.up1(torch.cat([self.upsample(m), d2], dim=1), t_emb)   # 16x16
        u2 = self.up2(torch.cat([self.upsample(u1), d1], dim=1), t_emb)  # 32x32

        return self.out_conv(u2)


class GaussianDiffusion:
    """Implements the DDPM forward (noising) and reverse (denoising)
    processes on top of a noise-prediction network such as SimpleUNet.

    Forward process: gradually add Gaussian noise to an image over T steps
    until it becomes pure noise, following a fixed schedule (`betas`).
    Reverse process: starting from pure noise, repeatedly ask the network
    "what noise did you add at this step?" and subtract it out, one step
    at a time, until a clean image is recovered.
    """

    def __init__(self, timesteps=500, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.timesteps = timesteps
        self.device = device

        # Linear noise schedule, as in the original DDPM paper.
        self.betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def q_sample(self, x0, t, noise):
        """Forward process: jump directly to a noised version of x0 at
        timestep t using the closed-form reparameterization
            x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise
        """
        alpha_bar_t = self.alpha_bars[t].view(-1, 1, 1, 1)
        return torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1 - alpha_bar_t) * noise

    def p_losses(self, model, x0, t):
        """Training objective: sample noise, corrupt x0 with it at
        timestep t, ask the model to predict that noise back out, and
        return the MSE between predicted and true noise (the standard
        DDPM "epsilon-prediction" loss).
        """
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        predicted_noise = model(x_t, t)
        return nn.functional.mse_loss(predicted_noise, noise)

    @torch.no_grad()
    def p_sample_step(self, model, x_t, t):
        """One reverse-diffusion step: predict the noise in x_t, then
        remove a scaled amount of it and (unless we're at the final step)
        add back a small amount of fresh noise, per the DDPM sampling
        formula.
        """
        t_batch = torch.full((x_t.shape[0],), t, device=x_t.device, dtype=torch.long)

        beta_t = self.betas[t]
        alpha_t = self.alphas[t]
        alpha_bar_t = self.alpha_bars[t]

        predicted_noise = model(x_t, t_batch)

        mean = (1 / torch.sqrt(alpha_t)) * (
            x_t - (beta_t / torch.sqrt(1 - alpha_bar_t)) * predicted_noise
        )

        if t == 0:
            return mean

        noise = torch.randn_like(x_t)
        return mean + torch.sqrt(beta_t) * noise

    @torch.no_grad()
    def sample(self, model, shape, device):
        """Full reverse loop: start from pure Gaussian noise and iterate
        p_sample_step from t = T-1 down to t = 0 to produce an image.
        """
        x_t = torch.randn(shape, device=device)

        for t in reversed(range(self.timesteps)):
            x_t = self.p_sample_step(model, x_t, t)

        return x_t
