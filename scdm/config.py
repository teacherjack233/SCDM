from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SpikingModelConfig:
    """Network settings for SCDM nodes.

    The default dimensions match the ANN CUGM MLP: 784 -> 200 -> 100 and
    100 -> 200 -> 784. The difference is that tensors carry a final time
    dimension and hidden activations are LIF spikes.
    """

    input_dim: int = 28 * 28
    hidden_dim: int = 200
    latent_dim: int = 100
    backbone: str = "mlp"
    image_channels: int = 1
    image_size: int = 28
    conv_channels: tuple[int, ...] = (32, 64, 128, 256)
    n_steps: int = 16
    k: int = 20
    threshold: float = 0.2
    membrane_decay: float = 0.25
    surrogate_width: float = 0.5
    psp_tau: float = 2.0
    direct_input: bool = True


@dataclass
class SpikingTrainConfig:
    """Training settings for SCDM.

    The objective is FSVAE-style reconstruction + PSP-MMD, so the bound used
    for CUGM expansion is the negative per-sample loss rather than an ELBO.
    Defaults follow the legacy CUGM experiments where possible.
    """

    epochs: int = 500
    batch_size: int = 64
    lr: float = 1e-4
    mmd_weight: float = 1.0
    spike_rate_weight: float = 0.0
    scheduled_sampling: bool = True
    schedule_start: float = 0.1
    schedule_end: float = 0.3
    threshold: float = 0.05
    adaptive_edges: bool = False
    dynamic_binarization: bool = False
    max_probe_batches: int = 16
    log_every: int = 50
    output_dir: str = "outputs_spiking"
    visualize_every: int = 25
    visualization_samples: int = 16
    checkpoint_dir: str = ""
    checkpoint_every: int = 0
    expansion_log_path: str = ""
    run_name: str = ""
    device: str = "cuda"
    seed: int = 123
