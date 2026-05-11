from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SpikeAct(torch.autograd.Function):
    """Heaviside spike with the rectangular surrogate gradient used by FSVAE."""

    @staticmethod
    def forward(ctx, input: torch.Tensor, threshold: float, width: float) -> torch.Tensor:
        ctx.save_for_backward(input)
        ctx.threshold = threshold
        ctx.width = width
        return (input > threshold).to(input.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        (input,) = ctx.saved_tensors
        width = ctx.width
        grad = (input - ctx.threshold).abs().lt(width).to(input.dtype) / (2.0 * width)
        return grad_output * grad, None, None


class LIFSpike(nn.Module):
    """Leaky integrate-and-fire activation over the final time dimension."""

    def __init__(
        self,
        threshold: float = 0.2,
        decay: float = 0.25,
        surrogate_width: float = 0.5,
    ) -> None:
        super().__init__()
        self.threshold = threshold
        self.decay = decay
        self.surrogate_width = surrogate_width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_steps = x.shape[-1]
        membrane = torch.zeros_like(x[..., 0])
        prev_spike = torch.zeros_like(membrane)
        spikes = []
        for step in range(n_steps):
            membrane = self.decay * membrane * (1.0 - prev_spike) + x[..., step]
            prev_spike = SpikeAct.apply(membrane, self.threshold, self.surrogate_width)
            spikes.append(prev_spike)
        return torch.stack(spikes, dim=-1)


class TimeBatchNorm(nn.BatchNorm1d):
    """Time-domain batch norm for tensors shaped ``(batch, channels, time)``."""

    def __init__(
        self,
        num_features: int,
        threshold: float = 0.2,
        alpha: float = 1.0,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        super().__init__(
            num_features,
            eps=eps,
            momentum=momentum,
            affine=affine,
            track_running_stats=track_running_stats,
        )
        self.threshold = threshold
        self.alpha = alpha

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.ndim != 3:
            raise ValueError("TimeBatchNorm expects input shaped (batch, channels, time).")

        exponential_average_factor = 0.0
        if self.training and self.track_running_stats:
            if self.num_batches_tracked is not None:
                self.num_batches_tracked += 1
                if self.momentum is None:
                    exponential_average_factor = 1.0 / float(self.num_batches_tracked)
                else:
                    exponential_average_factor = self.momentum

        if self.training:
            mean = input.mean(dim=(0, 2))
            var = input.var(dim=(0, 2), unbiased=False)
            n = input.numel() / input.size(1)
            with torch.no_grad():
                self.running_mean = (
                    exponential_average_factor * mean
                    + (1.0 - exponential_average_factor) * self.running_mean
                )
                unbiased = var * n / max(1.0, n - 1.0)
                self.running_var = (
                    exponential_average_factor * unbiased
                    + (1.0 - exponential_average_factor) * self.running_var
                )
        else:
            mean = self.running_mean
            var = self.running_var

        out = self.alpha * self.threshold * (
            input - mean.view(1, -1, 1)
        ) / torch.sqrt(var.view(1, -1, 1) + self.eps)
        if self.affine:
            out = out * self.weight.view(1, -1, 1) + self.bias.view(1, -1, 1)
        return out


class TimeBatchNorm2d(nn.BatchNorm2d):
    """tdBN for tensors shaped ``(batch, channels, height, width, time)``."""

    def __init__(
        self,
        num_features: int,
        threshold: float = 0.2,
        alpha: float = 1.0,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        super().__init__(
            num_features,
            eps=eps,
            momentum=momentum,
            affine=affine,
            track_running_stats=track_running_stats,
        )
        self.threshold = threshold
        self.alpha = alpha

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.ndim != 5:
            raise ValueError(
                "TimeBatchNorm2d expects input shaped "
                "(batch, channels, height, width, time)."
            )

        exponential_average_factor = 0.0
        if self.training and self.track_running_stats:
            if self.num_batches_tracked is not None:
                self.num_batches_tracked += 1
                if self.momentum is None:
                    exponential_average_factor = 1.0 / float(self.num_batches_tracked)
                else:
                    exponential_average_factor = self.momentum

        if self.training:
            mean = input.mean(dim=(0, 2, 3, 4))
            var = input.var(dim=(0, 2, 3, 4), unbiased=False)
            n = input.numel() / input.size(1)
            with torch.no_grad():
                self.running_mean = (
                    exponential_average_factor * mean
                    + (1.0 - exponential_average_factor) * self.running_mean
                )
                unbiased = var * n / max(1.0, n - 1.0)
                self.running_var = (
                    exponential_average_factor * unbiased
                    + (1.0 - exponential_average_factor) * self.running_var
                )
        else:
            mean = self.running_mean
            var = self.running_var

        out = self.alpha * self.threshold * (
            input - mean.view(1, -1, 1, 1, 1)
        ) / torch.sqrt(var.view(1, -1, 1, 1, 1) + self.eps)
        if self.affine:
            out = out * self.weight.view(1, -1, 1, 1, 1) + self.bias.view(1, -1, 1, 1, 1)
        return out


class TimeLinear(nn.Linear):
    """Linear layer applied independently at every timestep.

    Input and output shapes are ``(batch, channels, time)``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        bn: TimeBatchNorm | None = None,
        spike: LIFSpike | None = None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.bn = bn
        self.spike = spike

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x.transpose(1, 2), self.weight, self.bias).transpose(1, 2)
        if self.bn is not None:
            y = self.bn(y)
        if self.spike is not None:
            y = self.spike(y)
        return y


class TimeConv2d(nn.Conv3d):
    """2D convolution applied independently at every timestep."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        bn: TimeBatchNorm2d | None = None,
        spike: LIFSpike | None = None,
    ) -> None:
        kernel = _spatial_3tuple(kernel_size, temporal=1)
        stride3 = _spatial_3tuple(stride, temporal=1)
        padding3 = _spatial_3tuple(padding, temporal=0)
        dilation3 = _spatial_3tuple(dilation, temporal=1)
        super().__init__(
            in_channels,
            out_channels,
            kernel,
            stride3,
            padding3,
            dilation3,
            groups,
            bias,
        )
        self.bn = bn
        self.spike = spike

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.conv3d(
            x,
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
        if self.bn is not None:
            y = self.bn(y)
        if self.spike is not None:
            y = self.spike(y)
        return y


class TimeConvTranspose2d(nn.ConvTranspose3d):
    """2D transposed convolution applied independently at every timestep."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        output_padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        bn: TimeBatchNorm2d | None = None,
        spike: LIFSpike | None = None,
    ) -> None:
        kernel = _spatial_3tuple(kernel_size, temporal=1)
        stride3 = _spatial_3tuple(stride, temporal=1)
        padding3 = _spatial_3tuple(padding, temporal=0)
        output_padding3 = _spatial_3tuple(output_padding, temporal=0)
        dilation3 = _spatial_3tuple(dilation, temporal=1)
        super().__init__(
            in_channels,
            out_channels,
            kernel,
            stride3,
            padding3,
            output_padding3,
            groups,
            bias,
            dilation3,
        )
        self.bn = bn
        self.spike = spike

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.conv_transpose3d(
            x,
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            self.output_padding,
            self.groups,
            self.dilation,
        )
        if self.bn is not None:
            y = self.bn(y)
        if self.spike is not None:
            y = self.spike(y)
        return y


def _spatial_3tuple(value: int | tuple[int, int], temporal: int) -> tuple[int, int, int]:
    if isinstance(value, int):
        return (value, value, temporal)
    if len(value) != 2:
        raise ValueError(f"Expected an int or 2-tuple, got {value!r}.")
    return (value[0], value[1], temporal)


class PSP(nn.Module):
    """Post-synaptic-potential trace used by the FSVAE MMD objective."""

    def __init__(self, tau: float = 2.0) -> None:
        super().__init__()
        self.tau = tau

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        trace = torch.zeros_like(spikes[..., 0])
        traces = []
        for step in range(spikes.shape[-1]):
            trace = trace + (spikes[..., step] - trace) / self.tau
            traces.append(trace)
        return torch.stack(traces, dim=-1)


class MembraneOutputLayer(nn.Module):
    """Read a continuous image from the final-time membrane current."""

    def __init__(self, n_steps: int) -> None:
        super().__init__()
        coef = torch.pow(torch.tensor(0.8), torch.arange(n_steps - 1, -1, -1).float())
        self.register_buffer("coef", coef.view(1, 1, n_steps))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        coef = self.coef.view(*([1] * (x.ndim - 1)), -1)
        return torch.sum(x * coef, dim=-1)
