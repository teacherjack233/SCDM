from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torch import nn

from .config import SpikingModelConfig
from .fsvae import PosteriorBernoulliSTBP, PriorBernoulliSTBP
from .layers import (
    LIFSpike,
    MembraneOutputLayer,
    PSP,
    TimeBatchNorm,
    TimeBatchNorm2d,
    TimeConv2d,
    TimeConvTranspose2d,
    TimeLinear,
)
from .losses import (
    ann_bce_sum_per_sample,
    ann_mse_sum_per_sample,
    poisson_time,
    psp_mmd_per_sample,
    reconstruction_mse_per_sample,
    repeat_time,
    spike_rate_per_sample,
)


def _lif(config: SpikingModelConfig) -> LIFSpike:
    return LIFSpike(config.threshold, config.membrane_decay, config.surrogate_width)


def _bn(config: SpikingModelConfig, channels: int, alpha: float = 1.0) -> TimeBatchNorm:
    return TimeBatchNorm(channels, threshold=config.threshold, alpha=alpha)


def _bn2d(config: SpikingModelConfig, channels: int, alpha: float = 1.0) -> TimeBatchNorm2d:
    return TimeBatchNorm2d(channels, threshold=config.threshold, alpha=alpha)


def _to_fsvae_range(x: torch.Tensor) -> torch.Tensor:
    return 2.0 * x.clamp(0.0, 1.0) - 1.0


def _from_fsvae_range(x: torch.Tensor) -> torch.Tensor:
    return ((x + 1.0) / 2.0).clamp(0.0, 1.0)


def _is_conv32(config: SpikingModelConfig) -> bool:
    return config.backbone.lower() in {"conv", "conv32", "fsvae"}


def _conv_feature_size(config: SpikingModelConfig) -> int:
    size = config.image_size
    for _ in config.conv_channels:
        size = (size + 1) // 2
    if size != 2:
        raise ValueError(
            "conv32 backbone expects image_size=32 with four stride-2 conv layers "
            f"so the spatial feature is 2x2, got {size}x{size}."
        )
    return config.conv_channels[-1] * size * size


def _conv_decoder_feature_size(config: SpikingModelConfig) -> int:
    return config.conv_channels[0] * config.image_size * config.image_size


def _flat_to_time_image(x: torch.Tensor, config: SpikingModelConfig) -> torch.Tensor:
    expected = config.image_channels * config.image_size * config.image_size
    if x.shape[1] != expected:
        raise ValueError(
            f"conv32 backbone expected flattened image dim {expected}, got {x.shape[1]}."
        )
    return x.view(x.shape[0], config.image_channels, config.image_size, config.image_size)


class Conv32TimeEncoderTrunk(nn.Module):
    """FSVAE-style convolutional encoder trunk for 32x32 inputs."""

    def __init__(self, config: SpikingModelConfig) -> None:
        super().__init__()
        in_channels = config.image_channels
        modules: list[nn.Module] = []
        for out_channels in config.conv_channels:
            modules.append(
                TimeConv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    bn=_bn2d(config, out_channels),
                    spike=_lif(config),
                )
            )
            in_channels = out_channels
        self.net = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x)
        return torch.flatten(y, start_dim=1, end_dim=3)


class Conv32TimeDecoderInput(nn.Module):
    """FSVAE-style decoder trunk ending before the final output conv."""

    def __init__(self, config: SpikingModelConfig) -> None:
        super().__init__()
        self.config = config
        self.base_size = 2
        self.in_channels = config.conv_channels[-1]
        trunk_dim = _conv_feature_size(config)
        self.input = TimeLinear(
            config.latent_dim,
            trunk_dim,
            bn=_bn(config, trunk_dim),
            spike=_lif(config),
        )
        reversed_channels = list(config.conv_channels)[::-1]
        modules: list[nn.Module] = []
        for in_channels, out_channels in zip(reversed_channels, reversed_channels[1:]):
            modules.append(
                TimeConvTranspose2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1,
                    bn=_bn2d(config, out_channels),
                    spike=_lif(config),
                )
            )
        self.decoder = nn.Sequential(*modules)
        self.final_hidden = TimeConvTranspose2d(
            config.conv_channels[0],
            config.conv_channels[0],
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bn=_bn2d(config, config.conv_channels[0]),
            spike=_lif(config),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        y = self.input(z)
        y = y.view(
            y.shape[0],
            self.in_channels,
            self.base_size,
            self.base_size,
            y.shape[-1],
        )
        y = self.decoder(y)
        y = self.final_hidden(y)
        return torch.flatten(y, start_dim=1, end_dim=3)


class Conv32TimeDecoderHead(nn.Module):
    """Final FSVAE output convolution for a flattened 32x32 feature map."""

    def __init__(self, config: SpikingModelConfig) -> None:
        super().__init__()
        self.config = config
        self.final = TimeConvTranspose2d(
            config.conv_channels[0],
            config.image_channels,
            kernel_size=3,
            padding=1,
            bn=None,
            spike=None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.view(
            x.shape[0],
            self.config.conv_channels[0],
            self.config.image_size,
            self.config.image_size,
            x.shape[-1],
        )
        y = self.final(y)
        return torch.flatten(y, start_dim=1, end_dim=3)


class SpikingBaseNode(nn.Module):
    """FSVAE-style base node with an MLP or aligned 32x32 conv trunk.

    For 28x28 tasks the default width is the ANN CUGM MLP:
    ``input_dim -> hidden_dim -> latent_dim -> hidden_dim -> input_dim``.
    For 32x32 RGB tasks, ``backbone='conv32'`` uses the same four-stage
    convolution/deconvolution shape as the ANN runner. The latent mechanism
    follows FSVAE: a BernoulliSTBP posterior samples
    latent spikes from ``k`` candidates and an autoregressive BernoulliSTBP
    prior models ``p(z_t | z_<t)``.
    """

    def __init__(self, config: SpikingModelConfig, name: str | None = None) -> None:
        super().__init__()
        self.config = config
        self.name = name or "base"
        self.reference_bound: float | None = None
        self.p = 0.0

        if _is_conv32(config):
            self.encoder_feature_dim = _conv_feature_size(config)
            self.decoder_feature_dim = _conv_decoder_feature_size(config)
            self.encoder_trunk = Conv32TimeEncoderTrunk(config)
            before_latent_dim = self.encoder_feature_dim
            self.decoder_input = Conv32TimeDecoderInput(config)
            self.decoder_head = Conv32TimeDecoderHead(config)
        else:
            self.encoder_feature_dim = config.hidden_dim
            self.decoder_feature_dim = config.hidden_dim
            self.encoder_trunk = TimeLinear(
                config.input_dim,
                config.hidden_dim,
                bn=_bn(config, config.hidden_dim),
                spike=_lif(config),
            )
            before_latent_dim = config.hidden_dim
            self.decoder_input = TimeLinear(
                config.latent_dim,
                config.hidden_dim,
                bn=_bn(config, config.hidden_dim),
                spike=_lif(config),
            )
            self.decoder_head = TimeLinear(config.hidden_dim, config.input_dim, spike=None)

        self.before_latent_layer = TimeLinear(
            before_latent_dim,
            config.latent_dim,
            bn=_bn(config, config.latent_dim),
            spike=_lif(config),
        )
        self.posterior = PosteriorBernoulliSTBP(config)
        self.prior = PriorBernoulliSTBP(config)

        self.output_layer = MembraneOutputLayer(config.n_steps)
        self.psp = PSP(config.psp_tau)

    def time_code(self, x: torch.Tensor) -> torch.Tensor:
        if _is_conv32(self.config):
            image = _flat_to_time_image(_to_fsvae_range(x), self.config)
            if self.config.direct_input:
                return image.unsqueeze(-1).repeat(1, 1, 1, 1, self.config.n_steps)
            probs = x.clamp(0.0, 1.0)
            image_probs = _flat_to_time_image(probs, self.config)
            return torch.bernoulli(
                image_probs.unsqueeze(-1).expand(-1, -1, -1, -1, self.config.n_steps)
            )
        if self.config.direct_input:
            return repeat_time(_to_fsvae_range(x), self.config.n_steps)
        return poisson_time(x, self.config.n_steps)

    def encode(
        self,
        x: torch.Tensor,
        scheduled: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.encoder_trunk(self.time_code(x))
        latent_x = self.before_latent_layer(hidden)
        sampled_z, q_z = self.posterior(latent_x)
        p_z = self.prior(sampled_z, scheduled=scheduled, p=self.p)
        return sampled_z, q_z, p_z

    def decode(self, sampled_z: torch.Tensor) -> torch.Tensor:
        hidden = self.decoder_input(sampled_z)
        current = self.decoder_head(hidden)
        return torch.tanh(self.output_layer(current))

    def forward(self, x: torch.Tensor, scheduled: bool = False) -> dict[str, torch.Tensor]:
        sampled_z, q_z, p_z = self.encode(x, scheduled=scheduled)
        recon_model = self.decode(sampled_z)
        return {
            "reconstruction": _from_fsvae_range(recon_model),
            "reconstruction_model": recon_model,
            "target_model": _to_fsvae_range(x),
            "sampled_z": sampled_z,
            "q_z": q_z,
            "p_z": p_z,
        }

    def bound(
        self,
        x: torch.Tensor,
        n_samples: int = 1,
        beta: float = 1.0,
        objective: str = "mmd",
        scheduled: bool = False,
    ) -> dict[str, torch.Tensor]:
        del n_samples, objective
        out = self.forward(x, scheduled=scheduled)
        recons = reconstruction_mse_per_sample(out["target_model"], out["reconstruction_model"])
        ann_mse = ann_mse_sum_per_sample(x, out["reconstruction"])
        ann_bce = ann_bce_sum_per_sample(x, out["reconstruction"])
        distance = psp_mmd_per_sample(out["q_z"], out["p_z"], self.psp)
        rate = spike_rate_per_sample(out["sampled_z"])
        loss_per_sample = recons + beta * distance
        bound = -loss_per_sample
        return {
            "bound": bound,
            "loss": loss_per_sample.mean(),
            "reconstruction_loss": recons.detach(),
            "ann_mse": ann_mse.detach(),
            "ann_bce": ann_bce.detach(),
            "distance_loss": distance.detach(),
            "spike_rate": rate.detach(),
        }

    def update_p(
        self,
        epoch: int,
        max_epoch: int,
        start: float = 0.1,
        end: float = 0.3,
    ) -> None:
        denom = max(1, max_epoch)
        self.p = (end - start) * epoch / denom + start

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x, scheduled=False)["reconstruction"]

    @torch.no_grad()
    def sample(self, batch_size: int, device: torch.device | None = None) -> torch.Tensor:
        sampled_z = self.prior.sample(batch_size, device=device)
        return _from_fsvae_range(self.decode(sampled_z))

    def trainable_parameters(self) -> Iterable[nn.Parameter]:
        return (param for param in self.parameters() if param.requires_grad)


class SpikingSpecificNode(nn.Module):
    """FSVAE-style specific node connected to frozen spiking bases.

    The node keeps the FSVAE posterior/prior/scheduled-sampling mechanism.
    DEGM edge weights are used as synaptic gates: they mix base-node spike
    currents, then a LIF gate re-spikes the mixed feature before it reaches
    the node's own FSVAE latent posterior.
    """

    def __init__(
        self,
        config: SpikingModelConfig,
        base_nodes: Sequence[SpikingBaseNode],
        weights: torch.Tensor,
        adaptive: bool = False,
        name: str | None = None,
    ) -> None:
        super().__init__()
        if not base_nodes:
            raise ValueError("SpikingSpecificNode requires at least one base node.")
        self.config = config
        self.base_nodes = list(base_nodes)
        self.name = name or "specific"
        self.reference_bound: float | None = None
        self.adaptive = adaptive
        self.p = 0.0

        self.mix_spike = _lif(config)
        first_base = self.base_nodes[0]
        self.encoder_feature_dim = first_base.encoder_feature_dim
        self.decoder_feature_dim = first_base.decoder_feature_dim
        self.before_latent_layer = TimeLinear(
            self.encoder_feature_dim,
            config.latent_dim,
            bn=_bn(config, config.latent_dim),
            spike=_lif(config),
        )
        self.posterior = PosteriorBernoulliSTBP(config)
        self.prior = PriorBernoulliSTBP(config)
        if _is_conv32(config):
            self.decoder_head = Conv32TimeDecoderHead(config)
        else:
            self.decoder_head = TimeLinear(config.hidden_dim, config.input_dim, spike=None)
        self.output_layer = MembraneOutputLayer(config.n_steps)
        self.psp = PSP(config.psp_tau)

        weights = weights.detach().float()
        weights = weights / weights.sum().clamp_min(1e-12)
        if adaptive:
            self.edge_logits = nn.Parameter(weights.clamp_min(1e-8).log())
        else:
            self.register_buffer("edge_weights", weights)

    def weights(self) -> torch.Tensor:
        if self.adaptive:
            return torch.softmax(self.edge_logits, dim=0)
        return self.edge_weights

    def _mixed_encoder_hidden(self, x: torch.Tensor) -> torch.Tensor:
        hidden_stack = torch.stack(
            [base.encoder_trunk(base.time_code(x)) for base in self.base_nodes],
            dim=0,
        )
        current = torch.tensordot(self.weights().to(x.device), hidden_stack, dims=([0], [0]))
        return self.mix_spike(current)

    def encode(
        self,
        x: torch.Tensor,
        scheduled: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self._mixed_encoder_hidden(x)
        latent_x = self.before_latent_layer(hidden)
        sampled_z, q_z = self.posterior(latent_x)
        p_z = self.prior(sampled_z, scheduled=scheduled, p=self.p)
        return sampled_z, q_z, p_z

    def decode(self, sampled_z: torch.Tensor) -> torch.Tensor:
        hidden_stack = torch.stack(
            [base.decoder_input(sampled_z) for base in self.base_nodes],
            dim=0,
        )
        current = torch.tensordot(
            self.weights().to(sampled_z.device),
            hidden_stack,
            dims=([0], [0]),
        )
        hidden = self.mix_spike(current)
        return torch.tanh(self.output_layer(self.decoder_head(hidden)))

    def forward(self, x: torch.Tensor, scheduled: bool = False) -> dict[str, torch.Tensor]:
        sampled_z, q_z, p_z = self.encode(x, scheduled=scheduled)
        recon_model = self.decode(sampled_z)
        return {
            "reconstruction": _from_fsvae_range(recon_model),
            "reconstruction_model": recon_model,
            "target_model": _to_fsvae_range(x),
            "sampled_z": sampled_z,
            "q_z": q_z,
            "p_z": p_z,
        }

    def bound(
        self,
        x: torch.Tensor,
        n_samples: int = 1,
        beta: float = 1.0,
        objective: str = "mmd",
        scheduled: bool = False,
    ) -> dict[str, torch.Tensor]:
        del n_samples, objective
        out = self.forward(x, scheduled=scheduled)
        recons = reconstruction_mse_per_sample(out["target_model"], out["reconstruction_model"])
        ann_mse = ann_mse_sum_per_sample(x, out["reconstruction"])
        ann_bce = ann_bce_sum_per_sample(x, out["reconstruction"])
        distance = psp_mmd_per_sample(out["q_z"], out["p_z"], self.psp)
        rate = spike_rate_per_sample(out["sampled_z"])
        loss_per_sample = recons + beta * distance
        bound = -loss_per_sample
        return {
            "bound": bound,
            "loss": loss_per_sample.mean(),
            "reconstruction_loss": recons.detach(),
            "ann_mse": ann_mse.detach(),
            "ann_bce": ann_bce.detach(),
            "distance_loss": distance.detach(),
            "spike_rate": rate.detach(),
        }

    def update_p(
        self,
        epoch: int,
        max_epoch: int,
        start: float = 0.1,
        end: float = 0.3,
    ) -> None:
        denom = max(1, max_epoch)
        self.p = (end - start) * epoch / denom + start

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x, scheduled=False)["reconstruction"]

    def trainable_parameters(self) -> Iterable[nn.Parameter]:
        return (param for param in self.parameters() if param.requires_grad)
