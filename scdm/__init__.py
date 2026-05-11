"""SCDM: Spiking Continual Dynamic Mixture models."""

from .config import SpikingModelConfig, SpikingTrainConfig
from .data import TaskBundle, build_benchmark
from .graph import SpikingDynamicExpansionGraph
from .nodes import SpikingBaseNode, SpikingSpecificNode
from .presets import PRESET_ALIASES, PRESETS, ExperimentPreset, get_preset

__all__ = [
    "SpikingModelConfig",
    "SpikingTrainConfig",
    "SpikingBaseNode",
    "SpikingSpecificNode",
    "SpikingDynamicExpansionGraph",
    "TaskBundle",
    "build_benchmark",
    "ExperimentPreset",
    "PRESETS",
    "PRESET_ALIASES",
    "get_preset",
]
