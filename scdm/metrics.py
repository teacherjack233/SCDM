from __future__ import annotations

import torch


def _infer_image_shape(feature_dim: int) -> tuple[int, int, int] | None:
    side = int(feature_dim**0.5)
    if side * side == feature_dim:
        return 1, side, side
    if feature_dim % 3 == 0:
        side = int((feature_dim // 3) ** 0.5)
        if side * side * 3 == feature_dim:
            return 3, side, side
    return None


def _image_batch(x: torch.Tensor) -> torch.Tensor | None:
    shape = _infer_image_shape(x.flatten(start_dim=1).shape[1])
    if shape is None:
        return None
    channels, height, width = shape
    return x.flatten(start_dim=1).view(-1, channels, height, width).clamp(0.0, 1.0)


def _image_data_range(image) -> float:
    value = float(image.max() - image.min())
    return value if value > 1e-12 else 1.0


def _ssim_win_size(height: int, width: int) -> int | None:
    size = min(7, height, width)
    if size % 2 == 0:
        size -= 1
    return size if size >= 3 else None


def mse_sum(x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    """Appendix-I MSE: average squared L2 reconstruction error per sample."""

    return (x - recon).pow(2).flatten(start_dim=1).sum(dim=1).mean()


def bce_sum(x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    """Bernoulli reconstruction NLL summed over pixels and averaged."""

    recon = recon.clamp(1e-6, 1.0 - 1e-6)
    x = x.clamp(0.0, 1.0)
    values = -(x * recon.log() + (1.0 - x) * (1.0 - recon).log())
    return values.flatten(start_dim=1).sum(dim=1).mean()


def psnr_global(x: torch.Tensor, recon: torch.Tensor, max_value: float = 1.0) -> torch.Tensor:
    pixel_mse = (x - recon).pow(2).mean().clamp_min(1e-12)
    return 10.0 * torch.log10(torch.tensor(max_value**2, device=x.device) / pixel_mse)


def ssim_global(
    x: torch.Tensor,
    recon: torch.Tensor,
    max_value: float = 1.0,
    k1: float = 0.01,
    k2: float = 0.03,
) -> torch.Tensor:
    """A dependency-free global SSIM estimate for vectorized images."""

    x = x.flatten(start_dim=1)
    recon = recon.flatten(start_dim=1)
    c1 = (k1 * max_value) ** 2
    c2 = (k2 * max_value) ** 2

    mux = x.mean(dim=1)
    muy = recon.mean(dim=1)
    varx = x.var(dim=1, unbiased=False)
    vary = recon.var(dim=1, unbiased=False)
    cov = ((x - mux[:, None]) * (recon - muy[:, None])).mean(dim=1)

    numerator = (2 * mux * muy + c1) * (2 * cov + c2)
    denominator = (mux.pow(2) + muy.pow(2) + c1) * (varx + vary + c2)
    return (numerator / denominator.clamp_min(1e-12)).mean()


def ssim_image_average(x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    """Paper-style per-image SSIM averaged over the test set.

    The legacy TensorFlow code used skimage's image SSIM on each reconstructed
    image, then averaged over the dataset. We use the same path when skimage is
    available and fall back to the global vector formula for non-image tensors.
    """

    x_images = _image_batch(x)
    recon_images = _image_batch(recon)
    if x_images is None or recon_images is None:
        return ssim_global(x, recon)

    try:
        from skimage.metrics import structural_similarity
    except ImportError:
        return ssim_global(x, recon)

    scores: list[float] = []
    real_np = x_images.detach().cpu().numpy()
    recon_np = recon_images.detach().cpu().numpy()
    for real, restored in zip(real_np, recon_np):
        if real.shape[0] == 1:
            real_image = real[0]
            restored_image = restored[0]
            channel_axis = None
        else:
            real_image = real.transpose(1, 2, 0)
            restored_image = restored.transpose(1, 2, 0)
            channel_axis = -1
        win_size = _ssim_win_size(real_image.shape[0], real_image.shape[1])
        if win_size is None:
            scores.append(float(ssim_global(torch.as_tensor(real[None]), torch.as_tensor(restored[None]))))
            continue
        kwargs = {
            "data_range": _image_data_range(real_image),
            "win_size": win_size,
            "channel_axis": channel_axis,
        }
        try:
            value = structural_similarity(real_image, restored_image, **kwargs)
        except TypeError:
            kwargs.pop("channel_axis")
            kwargs["multichannel"] = channel_axis is not None
            value = structural_similarity(real_image, restored_image, **kwargs)
        scores.append(float(value))
    return torch.tensor(scores, dtype=x.dtype, device=x.device).mean()


def psnr_image_average(x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    """Paper-style per-image PSNR averaged over the test set."""

    x_images = _image_batch(x)
    recon_images = _image_batch(recon)
    if x_images is None or recon_images is None:
        return psnr_global(x, recon)

    try:
        from skimage.metrics import peak_signal_noise_ratio
    except ImportError:
        return psnr_global(x, recon)

    scores: list[float] = []
    real_np = x_images.detach().cpu().numpy()
    recon_np = recon_images.detach().cpu().numpy()
    for real, restored in zip(real_np, recon_np):
        if real.shape[0] == 1:
            real_image = real[0]
            restored_image = restored[0]
        else:
            real_image = real.transpose(1, 2, 0)
            restored_image = restored.transpose(1, 2, 0)
        scores.append(
            float(
                peak_signal_noise_ratio(
                    real_image,
                    restored_image,
                    data_range=_image_data_range(real_image),
                )
            )
        )
    return torch.tensor(scores, dtype=x.dtype, device=x.device).mean()


def reconstruction_report(x: torch.Tensor, recon: torch.Tensor) -> dict[str, float]:
    return {
        "mse": mse_sum(x, recon).item(),
        "bce": bce_sum(x, recon).item(),
        "ssim": ssim_image_average(x, recon).item(),
        "psnr": psnr_image_average(x, recon).item(),
    }
