from __future__ import annotations

import random

import torch
from torch import nn

from .config import SpikingModelConfig
from .layers import LIFSpike, TimeBatchNorm, TimeLinear


def _lif(config: SpikingModelConfig) -> LIFSpike:
    return LIFSpike(config.threshold, config.membrane_decay, config.surrogate_width)


def _bn(config: SpikingModelConfig, channels: int, alpha: float = 1.0) -> TimeBatchNorm:
    return TimeBatchNorm(channels, threshold=config.threshold, alpha=alpha)


class PosteriorBernoulliSTBP(nn.Module):
    """FSVAE posterior q(z_t | x_<=t, z_<t) with k spike candidates."""

    def __init__(self, config: SpikingModelConfig) -> None:
        super().__init__()
        self.channels = config.latent_dim
        self.k = config.k
        self.n_steps = config.n_steps
        self.layers = nn.Sequential(
            TimeLinear(
                self.channels * 2,
                self.channels * 2,
                bn=_bn(config, self.channels * 2, alpha=2.0),
                spike=_lif(config),
            ),
            TimeLinear(
                self.channels * 2,
                self.channels * 4,
                bn=_bn(config, self.channels * 4, alpha=2.0),
                spike=_lif(config),
            ),
            TimeLinear(
                self.channels * 4,
                self.channels * self.k,
                bn=_bn(config, self.channels * self.k, alpha=2.0),
                spike=_lif(config),
            ),
        )
        self.register_buffer("initial_input", torch.zeros(1, self.channels, 1))

    def _sample_index(self, batch_size: int, device: torch.device) -> torch.Tensor:
        base = torch.arange(
            start=0,
            end=batch_size * self.channels * self.k,
            step=self.k,
            device=device,
        )
        return torch.randint(0, self.k, (batch_size * self.channels,), device=device) + base

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.shape[0]
        random_indices: list[torch.Tensor] = []

        with torch.no_grad():
            z_t_minus = self.initial_input.repeat(batch_size, 1, 1)
            for t in range(self.n_steps - 1):
                inputs = torch.cat([x[..., : t + 1].detach(), z_t_minus.detach()], dim=1)
                outputs = self.layers(inputs)
                q_z_t = outputs[..., -1]
                random_index = self._sample_index(batch_size, x.device)
                random_indices.append(random_index)
                z_t = q_z_t.reshape(batch_size * self.channels * self.k)[random_index]
                z_t = z_t.view(batch_size, self.channels, 1)
                z_t_minus = torch.cat([z_t_minus, z_t], dim=-1)

        z_t_minus = z_t_minus.detach()
        q_z_flat = self.layers(torch.cat([x, z_t_minus], dim=1))
        sampled_z = None
        for t in range(self.n_steps):
            if t == self.n_steps - 1:
                random_index = self._sample_index(batch_size, x.device)
            else:
                random_index = random_indices[t]
            sampled_z_t = q_z_flat[..., t].reshape(
                batch_size * self.channels * self.k
            )[random_index]
            sampled_z_t = sampled_z_t.view(batch_size, self.channels, 1)
            if sampled_z is None:
                sampled_z = sampled_z_t
            else:
                sampled_z = torch.cat([sampled_z, sampled_z_t], dim=-1)

        q_z = q_z_flat.view(batch_size, self.channels, self.k, self.n_steps)
        return sampled_z, q_z


class PriorBernoulliSTBP(nn.Module):
    """FSVAE autoregressive prior p(z_t | z_<t), including scheduled sampling."""

    def __init__(self, config: SpikingModelConfig) -> None:
        super().__init__()
        self.channels = config.latent_dim
        self.k = config.k
        self.n_steps = config.n_steps
        self.layers = nn.Sequential(
            TimeLinear(
                self.channels,
                self.channels * 2,
                bn=_bn(config, self.channels * 2, alpha=2.0),
                spike=_lif(config),
            ),
            TimeLinear(
                self.channels * 2,
                self.channels * 4,
                bn=_bn(config, self.channels * 4, alpha=2.0),
                spike=_lif(config),
            ),
            TimeLinear(
                self.channels * 4,
                self.channels * self.k,
                bn=_bn(config, self.channels * self.k, alpha=2.0),
                spike=_lif(config),
            ),
        )
        self.register_buffer("initial_input", torch.zeros(1, self.channels, 1))

    def forward(
        self,
        z: torch.Tensor,
        scheduled: bool = False,
        p: float | None = None,
    ) -> torch.Tensor:
        if scheduled:
            return self._forward_scheduled_sampling(z, p or 0.0)
        return self._forward(z)

    def _forward(self, z: torch.Tensor) -> torch.Tensor:
        batch_size = z.shape[0]
        z = z.detach()
        z0 = self.initial_input.repeat(batch_size, 1, 1)
        inputs = torch.cat([z0, z[..., :-1]], dim=-1)
        outputs = self.layers(inputs)
        return outputs.view(batch_size, self.channels, self.k, self.n_steps)

    def _forward_scheduled_sampling(self, z: torch.Tensor, p: float) -> torch.Tensor:
        batch_size = z.shape[0]
        z = z.detach()
        z_t_minus = self.initial_input.repeat(batch_size, 1, 1)
        if self.training:
            with torch.no_grad():
                for t in range(self.n_steps - 1):
                    if t >= 5 and random.random() < p:
                        outputs = self.layers(z_t_minus.detach())
                        p_z_t = outputs[..., -1]
                        prob1 = p_z_t.view(batch_size, self.channels, self.k).mean(-1)
                        prob1 = prob1 + 1e-3 * torch.randn_like(prob1)
                        z_t = (prob1 > 0.5).to(z.dtype).view(batch_size, self.channels, 1)
                        z_t_minus = torch.cat([z_t_minus, z_t], dim=-1)
                    else:
                        z_t_minus = torch.cat([z_t_minus, z[..., t].unsqueeze(-1)], dim=-1)
        else:
            z_t_minus = torch.cat([z_t_minus, z[..., :-1]], dim=-1)

        z_t_minus = z_t_minus.detach()
        p_z = self.layers(z_t_minus)
        return p_z.view(batch_size, self.channels, self.k, self.n_steps)

    def sample(self, batch_size: int, device: torch.device | None = None) -> torch.Tensor:
        z_minus_t = self.initial_input.repeat(batch_size, 1, 1)
        if device is not None:
            z_minus_t = z_minus_t.to(device)
        for _ in range(self.n_steps):
            outputs = self.layers(z_minus_t)
            p_z_t = outputs[..., -1]
            base = torch.arange(
                start=0,
                end=batch_size * self.channels * self.k,
                step=self.k,
                device=z_minus_t.device,
            )
            random_index = (
                torch.randint(0, self.k, (batch_size * self.channels,), device=z_minus_t.device)
                + base
            )
            z_t = p_z_t.reshape(batch_size * self.channels * self.k)[random_index]
            z_t = z_t.view(batch_size, self.channels, 1)
            z_minus_t = torch.cat([z_minus_t, z_t], dim=-1)
        return z_minus_t[..., 1:]
