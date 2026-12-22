"""Forward process, training loss and DDIM sampler with temporal dynamics."""

import math

import torch
import torch.nn.functional as F
from torch import nn


def cosine_alpha_bar(timesteps, s=0.008, max_beta=0.999):
    t = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    betas = (1 - f[1:] / f[:-1]).clamp(max=max_beta)
    return torch.cumprod(1 - betas, dim=0)


def apply(matrix, video):
    """Mix a (B, T, C, H, W) video along time with a (B, S, T) matrix."""
    return torch.einsum("bst,btchw->bschw", matrix, video)


def solve(matrix, video):
    """Invert ``apply`` for a lower-triangular matrix."""
    x = torch.linalg.solve_triangular(matrix, video.flatten(2), upper=False)
    return x.view_as(video)


class DynamicalDiffusion(nn.Module):
    """Latent video diffusion whose signal and noise are mixed over time.

    All videos are latents of shape (B, T, C, H, W). ``observed`` holds the N
    clean context frames and ``future`` the M frames to predict.
    """

    def __init__(self, denoiser, dynamics, timesteps=1000, eta=0.5):
        super().__init__()
        self.denoiser = denoiser
        self.dynamics = dynamics
        self.timesteps = timesteps
        self.eta = eta
        self.register_buffer("alpha_bar", cosine_alpha_bar(timesteps), persistent=False)

    def coefficients(self, t, observed, num_future):
        """Return sqrt(alpha_bar), sqrt(1 - alpha_bar) and (H, G, B) at step t.

        ``t = -1`` is the clean endpoint, where the operator is the identity.
        """
        alpha_bar = torch.where(t < 0, 1.0, self.alpha_bar[t.clamp_min(0)])
        gamma = 1 - self.eta * (1 - alpha_bar)
        operators = self.dynamics.operators(gamma, observed.shape[1], num_future, observed.dtype)
        a, s = (x.to(observed.dtype).view(-1, 1, 1, 1, 1)
                for x in (alpha_bar.sqrt(), (1 - alpha_bar).sqrt()))
        return a, s, operators

    def loss(self, observed, future):
        t = torch.randint(self.timesteps, (len(future),), device=future.device)
        a, s, (H, G, B) = self.coefficients(t, observed, future.shape[1])
        noise = apply(B, torch.randn_like(future))
        z = a * (apply(H, observed) + apply(G, future)) + s * noise
        return F.mse_loss(self.denoiser(z, t, observed), noise)

    @torch.no_grad()
    def sample(self, observed, num_future, steps=50):
        """Deterministic DDIM: undo the mixing at t, reapply it at t_next."""
        b, _, c, h, w = observed.shape
        stride = self.timesteps // steps
        grid = [-1] + [i * stride + 1 for i in range(steps)]

        def coefficients(t):
            return self.coefficients(torch.full((b,), t, device=observed.device), observed, num_future)

        a, s, (H, G, B) = coefficients(grid[-1])
        z = apply(B, torch.randn(b, num_future, c, h, w, device=observed.device))
        for t, t_next in zip(grid[:0:-1], grid[-2::-1]):
            mixed_noise = self.denoiser(z, torch.full((b,), t, device=z.device), observed)
            x = solve(G, (z - s * mixed_noise) / a - apply(H, observed))
            noise = solve(B, mixed_noise)
            a, s, (H, G, B) = coefficients(t_next)
            z = a * (apply(H, observed) + apply(G, x)) + s * apply(B, noise)
        return z
