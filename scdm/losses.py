from __future__ import annotations

import torch
from torch.nn import functional as F

from .layers import PSP


def flatten_images(x: torch.Tensor) -> torch.Tensor:
    """Return a float tensor shaped as ``(batch, features)``."""

    if x.ndim > 2:
        x = x.flatten(start_dim=1)
    return x.float()


def repeat_time(x: torch.Tensor, n_steps: int) -> torch.Tensor:
    """Direct FSVAE-style time coding: ``(B,D) -> (B,D,T)``."""

    return x.unsqueeze(-1).repeat(1, 1, n_steps)


def poisson_time(x: torch.Tensor, n_steps: int) -> torch.Tensor:
    """Optional Bernoulli rate coding for ablations."""

    probs = x.clamp(0.0, 1.0).unsqueeze(-1).expand(-1, -1, n_steps)
    return torch.bernoulli(probs)


def psp_mmd_per_sample(q_spikes: torch.Tensor, p_spikes: torch.Tensor, psp: PSP) -> torch.Tensor:
    if q_spikes.ndim == 4:
        q_spikes = q_spikes.mean(dim=2)
    if p_spikes.ndim == 4:
        p_spikes = p_spikes.mean(dim=2)
    q_trace = psp(q_spikes)
    p_trace = psp(p_spikes)
    return (q_trace - p_trace).pow(2).mean(dim=(1, 2))


def reconstruction_mse_per_sample(x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(recon, x, reduction="none").mean(dim=1)


def ann_mse_sum_per_sample(x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    """ANN-CUGM / Appendix-I MSE: squared L2 reconstruction error per sample."""

    return (x - recon).pow(2).flatten(start_dim=1).sum(dim=1)


def ann_bce_sum_per_sample(x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    """ANN-CUGM Bernoulli reconstruction NLL scale.

    The ANN VAE training objective uses Bernoulli log likelihood summed over
    pixels. For probabilities this is the same scale as binary cross entropy
    summed over the flattened image; random 0.5 reconstructions on MNIST are
    about 784 * log(2) = 543.
    """

    recon = recon.clamp(1e-6, 1.0 - 1e-6)
    return F.binary_cross_entropy(recon, x.clamp(0.0, 1.0), reduction="none").flatten(
        start_dim=1
    ).sum(dim=1)


def spike_rate_per_sample(spikes: torch.Tensor) -> torch.Tensor:
    return spikes.mean(dim=(1, 2))
