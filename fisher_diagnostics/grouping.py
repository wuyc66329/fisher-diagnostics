"""Inspectable heuristics for mapping parameter names to diagnostic groups."""

from __future__ import annotations

import re
from collections.abc import Callable

from torch import nn

_TRANSFORMER_BLOCK = re.compile(r"(?:^|\.)(?:layers|layer|blocks|h)\.\d+(?=\.|$)")
_COMPUTATIONAL_MODULES = (
    nn.Linear,
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.MultiheadAttention,
    nn.Embedding,
)


def default_layer_name(parameter_name: str) -> str:
    """Group a parameter with its directly named owning module."""

    parts = parameter_name.split(".")
    terminal = {"weight", "bias", "in_proj_weight", "in_proj_bias"}
    if len(parts) > 1 and parts[-1] in terminal:
        return ".".join(parts[:-1])
    return parameter_name


def transformer_block_name(parameter_name: str) -> str | None:
    """Return a common Transformer block prefix, if one is present."""

    match = _TRANSFORMER_BLOCK.search(parameter_name)
    return parameter_name[: match.end()] if match else None


def auto_layer_name(parameter_name: str) -> str:
    """Apply name-only Transformer and module heuristics to one parameter."""

    return transformer_block_name(parameter_name) or default_layer_name(parameter_name)


def pattern_layer_grouper(pattern: str) -> Callable[[str], str]:
    """Group by the prefix ending at the first regex match, with auto fallback."""

    compiled = re.compile(pattern)

    def group(parameter_name: str) -> str:
        match = compiled.search(parameter_name)
        if match:
            return parameter_name[: match.end()].rstrip(".")
        return auto_layer_name(parameter_name)

    return group


def auto_group_layers(
    model: nn.Module, *, layer_pattern: str | None = None
) -> dict[str, list[str]]:
    """Return ``{group: [parameter_names]}`` using reviewable heuristics.

    Common Transformer blocks are grouped first. Otherwise computational modules
    such as Linear/Conv/MultiheadAttention form groups. Remaining parameters fall
    back to their direct module name. This is not an architecture parser; callers
    should inspect the returned mapping before interpreting the resulting curves.
    """

    parameters = dict(model.named_parameters())
    assignment: dict[str, str] = {}

    if layer_pattern is not None:
        custom = pattern_layer_grouper(layer_pattern)
        for name in parameters:
            assignment[name] = custom(name)
    else:
        for name in parameters:
            block = transformer_block_name(name)
            if block is not None:
                assignment[name] = block

        if not assignment:
            owners = {id(parameter): name for name, parameter in parameters.items()}
            for module_name, module in model.named_modules():
                if not module_name or not isinstance(module, _COMPUTATIONAL_MODULES):
                    continue
                for parameter in module.parameters(recurse=True):
                    name = owners.get(id(parameter))
                    if name is not None and name not in assignment:
                        assignment[name] = module_name

    groups: dict[str, list[str]] = {}
    for name in parameters:
        group = assignment.get(name, auto_layer_name(name))
        groups.setdefault(group, []).append(name)
    return groups


def model_layer_grouper(
    model: nn.Module, *, layer_pattern: str | None = None
) -> Callable[[str], str]:
    """Create a callable from the same mapping returned by auto_group_layers."""

    groups = auto_group_layers(model, layer_pattern=layer_pattern)
    reverse = {
        parameter_name: group
        for group, parameter_names in groups.items()
        for parameter_name in parameter_names
    }
    fallback = (
        pattern_layer_grouper(layer_pattern)
        if layer_pattern is not None
        else auto_layer_name
    )
    return lambda parameter_name: reverse.get(parameter_name, fallback(parameter_name))
