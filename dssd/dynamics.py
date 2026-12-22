"""Temporal operators: DSSD and the DPM / DyDiff baselines.

Every operator is the Cholesky factor of a unit-diagonal Toeplitz correlation
matrix, so it is causal, invertible and keeps each frame at unit variance.
The methods differ only in the autocorrelation they define.
"""

import math

import torch
from torch import nn


class TemporalDynamics(nn.Module):
    """Base class. Subclasses define ``autocorrelation``."""

    def autocorrelation(self, gamma, length):
        """Return correlations at lags ``0..length-1`` with shape (B, length)."""
        raise NotImplementedError

    def matrix(self, gamma, length):
        """Return the lower-triangular operator W with shape (B, length, length)."""
        kappa = self.autocorrelation(gamma.double(), length)
        index = torch.arange(length, device=gamma.device)
        return torch.linalg.cholesky(kappa[:, (index[:, None] - index[None]).abs()])

    def operators(self, gamma, num_observed, num_future, dtype=torch.float32):
        """Return (H, G, B) for dynamics levels ``gamma`` of shape (B,).

        H: observed history -> future signal, shape (B, M, N)
        G: future signal -> future signal,    shape (B, M, M)
        B: future noise -> future noise,      shape (B, M, M)
        """
        n, m = num_observed, num_future
        w = self.matrix(gamma, n + m).to(dtype)
        # The leading block of a Cholesky factor is the factor of the leading
        # block, so the length-M noise operator is read off the same matrix.
        return w[:, n:, :n], w[:, n:, n:], w[:, :m, :m]


class IdentityDynamics(TemporalDynamics):
    """No temporal mixing: standard diffusion (DPM)."""

    def autocorrelation(self, gamma, length):
        kappa = gamma.new_zeros(len(gamma), length)
        kappa[:, 0] = 1
        return kappa


class EMADynamics(TemporalDynamics):
    """Fixed exponential moving average of DyDiff (Guo et al., ICLR 2025)."""

    def autocorrelation(self, gamma, length):
        lags = torch.arange(length, device=gamma.device, dtype=gamma.dtype)
        return (1 - gamma).sqrt()[:, None] ** lags


class StateSpaceDynamics(TemporalDynamics):
    """Learned stationary state-space operator of DSSD.

    Each mode has a decay rate a > 0, a frequency omega and a weight r, giving
    3 * num_modes parameters shared across frames, pixels and diffusion steps.
    """

    def __init__(self, num_modes=6, decay_min=0.12, decay_max=3.0):
        super().__init__()
        decay = torch.logspace(math.log10(decay_min), math.log10(decay_max), num_modes)
        # A mode at zero frequency receives no frequency gradient, so all
        # initial frequencies are nonzero.
        frequency = 2 * math.pi * (torch.arange(num_modes) + 0.5) / num_modes
        self.log_decay = nn.Parameter(decay.log())
        self.frequency = nn.Parameter(frequency)
        self.logits = nn.Parameter(torch.zeros(num_modes))

    def autocorrelation(self, gamma, length):
        decay = self.log_decay.double().clamp(-9, 3).exp()
        frequency = self.frequency.double().clamp(0, 2 * math.pi)
        weight = self.logits.double().softmax(0)

        # Discrete poles exp(step * lambda) together with their conjugates.
        step = -(1 - gamma).clamp_min(1e-30).log()
        exponent = step[:, None] * torch.complex(-decay / 2, frequency)
        exponent = torch.cat((exponent, exponent.conj()), dim=1)  # (B, 2P)
        coef = torch.cat((weight, weight)) / 2

        lags = torch.arange(length, device=gamma.device, dtype=gamma.dtype)
        powers = (exponent[..., None] * lags).exp()  # (B, 2P, L)
        kernel = (coef[:, None] * powers).sum(1).real

        # sum_l u_l u_{l+d}, summed over an infinite horizon in closed form.
        pair = coef[:, None] * coef / (1 - (exponent[:, :, None] + exponent[:, None]).exp())
        tail = (pair.sum(1)[..., None] * powers).sum(1).real
        energy = tail[:, :1]
        kernel, tail = kernel / energy.sqrt(), tail / energy

        # Impulse response: w_0 = sqrt(gamma), w_k = sqrt(1 - gamma) u_{k-1}.
        cross = (gamma * (1 - gamma)).sqrt()[:, None] * kernel[:, :-1]
        kappa = cross + (1 - gamma)[:, None] * tail[:, 1:]
        return torch.cat((torch.ones_like(energy), kappa), dim=1)


DYNAMICS = {"dpm": IdentityDynamics, "dydiff": EMADynamics, "dssd": StateSpaceDynamics}


def build_dynamics(name, **kwargs):
    return DYNAMICS[name](**kwargs)
