from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ExperimentPreset:
    """Resolved settings for one SCDM experiment."""

    name: str
    benchmark: str
    description: str
    epochs: int = 500
    batch_size: int = 64
    lr: float = 1e-4
    hidden_dim: int = 200
    latent_dim: int = 100
    backbone: str = "mlp"
    image_channels: int = 1
    image_size: int = 28
    n_steps: int = 16
    k: int = 20
    mmd_weight: float = 1.0
    threshold: float = 0.05
    adaptive_edges: bool = False
    dynamic_binarization: bool = True
    spiking_objective: str = "psp_mmd"
    eval_samples_reference: int = 5000
    legacy_ann_objective: str = "iwae_elbo"
    legacy_ann_n_samples: int = 50
    legacy_ann_threshold: float | None = 35.0
    input_dim_hint: int | None = None
    channels_hint: int | None = None
    source_scripts: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PRESETS: dict[str, ExperimentPreset] = {
    "split-mnist-spiking": ExperimentPreset(
        name="split-mnist-spiking",
        benchmark="split-mnist",
        description="SCDM on the legacy five-task split MNIST setting.",
        source_scripts=(
            "DMix_IVAE_5MNIST.py",
            "FiveRun_DMix_IWELBO50_MNIST.py",
            "FiveRun_DMix_IWELBO5_MNIST.py",
            "FiveRun_DMix_ELBO_MNIST.py",
            "FiveRun_LIMix_Unsupervised_IWELBO50_MNIST.py",
        ),
    ),
    "split-fashion-spiking": ExperimentPreset(
        name="split-fashion-spiking",
        benchmark="split-fashion",
        description="SCDM on the legacy five-task split Fashion-MNIST setting.",
        source_scripts=(
            "DMix_IVAE_5Fashion.py",
            "FiveRun_DMix_IWELBO50_Fashion.py",
            "FiveRun_DMix_IWELBO5_Fashion.py",
            "FiveRun_DMix_ELBO_Fashion.py",
            "FiveRun_LIMix_Unsupervised_IWELBO50_Fashion.py",
        ),
    ),
    "cugm-cross-domain": ExperimentPreset(
        name="cugm-cross-domain",
        benchmark="cugm-cross-domain",
        description="Original CUGM four-domain order: MNIST, Fashion, inverse MNIST, inverse Fashion.",
        legacy_ann_threshold=100.0,
        source_scripts=("data_hand.py:GiveLifelongTasks_AcrossDomain",),
    ),
    "cofmi": ExperimentPreset(
        name="cofmi",
        benchmark="cofmi",
        description="COFMI order used by the old cross-domain scripts.",
        legacy_ann_threshold=100.0,
        source_scripts=(
            "DMix_IVAE_5Weighted_CrossDomain.py",
            "FiveRun_LIMix_Unsupervised_IWELBO50_CrossDomain.py",
        ),
    ),
    "cofmi-4": ExperimentPreset(
        name="cofmi-4",
        benchmark="cofmi-4",
        description="Four-task cross-domain order: MNIST, Fashion, Caltech101, Omniglot.",
        legacy_ann_threshold=100.0,
        source_scripts=("DMix_IVAE_CrossDomain_Long4Tasks.py",),
    ),
    "msfir": ExperimentPreset(
        name="msfir",
        benchmark="msfir",
        description="MSFIR-style 32x32 RGB benchmark: MNIST, SVHN, Fashion, inverse Fashion, rotated MNIST.",
        threshold=0.02,
        legacy_ann_threshold=80.0,
        dynamic_binarization=False,
        backbone="conv32",
        image_channels=3,
        image_size=32,
        input_dim_hint=3 * 32 * 32,
        channels_hint=3,
        source_scripts=("train_degm.py --benchmark msfir",),
    ),
    "msfir-legacy": ExperimentPreset(
        name="msfir-legacy",
        benchmark="msfir-legacy",
        description="Legacy RGB order found in BatchEnsemble utilities: MNIST, SVHN, Fashion, inverse Fashion, inverse MNIST.",
        threshold=0.02,
        legacy_ann_threshold=80.0,
        dynamic_binarization=False,
        backbone="conv32",
        image_channels=3,
        image_size=32,
        input_dim_hint=3 * 32 * 32,
        channels_hint=3,
        source_scripts=("BatchEnsemble_Student_FiveTasks.py",),
    ),
    "msfir-cifar": ExperimentPreset(
        name="msfir-cifar",
        benchmark="msfir-cifar",
        description="RGB legacy extension that also includes CIFAR10 as a task.",
        threshold=0.02,
        legacy_ann_threshold=80.0,
        dynamic_binarization=False,
        backbone="conv32",
        image_channels=3,
        image_size=32,
        input_dim_hint=3 * 32 * 32,
        channels_hint=3,
        source_scripts=("BatchEnsemble_Student_FiveTasks.py",),
    ),
    "cifar10": ExperimentPreset(
        name="cifar10",
        benchmark="cifar10",
        description="Single-task CIFAR10 reconstruction/generation smoke experiment.",
        threshold=0.02,
        legacy_ann_threshold=None,
        dynamic_binarization=False,
        backbone="conv32",
        image_channels=3,
        image_size=32,
        input_dim_hint=3 * 32 * 32,
        channels_hint=3,
        source_scripts=("BatchEnsemble_Student_FiveTasks.py",),
    ),
    "split-cifar10": ExperimentPreset(
        name="split-cifar10",
        benchmark="split-cifar10",
        description="Five two-class CIFAR10 tasks in the same style as split MNIST/Fashion.",
        threshold=0.02,
        legacy_ann_threshold=None,
        dynamic_binarization=False,
        backbone="conv32",
        image_channels=3,
        image_size=32,
        input_dim_hint=3 * 32 * 32,
        channels_hint=3,
        source_scripts=("BatchEnsemble_Student_FiveTasks.py",),
    ),
}

PRESET_ALIASES: dict[str, str] = {
    "split-mnist-iwelbo50": "split-mnist-spiking",
    "split-mnist-iwelbo5": "split-mnist-spiking",
    "split-mnist-elbo": "split-mnist-spiking",
    "split-fashion-iwelbo50": "split-fashion-spiking",
    "split-fashion-iwelbo5": "split-fashion-spiking",
    "split-fashion-elbo": "split-fashion-spiking",
}


def get_preset(name: str) -> ExperimentPreset:
    name = PRESET_ALIASES.get(name, name)
    try:
        return PRESETS[name]
    except KeyError as exc:
        choices = ", ".join(sorted(PRESETS))
        raise KeyError(f"Unknown preset '{name}'. Available presets: {choices}") from exc
