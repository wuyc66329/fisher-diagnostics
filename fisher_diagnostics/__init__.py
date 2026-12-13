"""Runnable, scope-aware Fisher-information-inspired training diagnostics."""

from .channels import ChannelSnapshot, LayerSNR, snr_proxy, snr_verdict
from .diagnostics import SNRDiagnostic
from .facade import Diagnostics
from .grouping import (
    auto_group_layers,
    auto_layer_name,
    default_layer_name,
    model_layer_grouper,
    pattern_layer_grouper,
)
from .providers import AdamMomentProvider, GradientMomentProvider, MomentProvider
from .schedulers import SNRLayerLRScheduler, layer_parameter_groups, snr_lr_scale

__all__ = [
    "AdamMomentProvider",
    "ChannelSnapshot",
    "Diagnostics",
    "GradientMomentProvider",
    "LayerSNR",
    "MomentProvider",
    "SNRDiagnostic",
    "SNRLayerLRScheduler",
    "auto_group_layers",
    "auto_layer_name",
    "default_layer_name",
    "layer_parameter_groups",
    "model_layer_grouper",
    "pattern_layer_grouper",
    "snr_lr_scale",
    "snr_proxy",
    "snr_verdict",
]

__version__ = "0.2.0"
