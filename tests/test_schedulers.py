import pytest
import torch
from torch import nn

from fisher_diagnostics import (
    SNRLayerLRScheduler,
    layer_parameter_groups,
    snr_lr_scale,
)


def test_lr_scale_clamps_both_ends():
    assert snr_lr_scale(0.5, r_target=0.2, r_min=0.05) == 1.0
    assert snr_lr_scale(0.1, r_target=0.2, r_min=0.05) == pytest.approx(0.5)
    assert snr_lr_scale(0.0, r_target=0.2, r_min=0.05) == 0.05


def test_named_optimizer_groups_receive_layer_lrs():
    model = nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 1))
    groups = layer_parameter_groups(model, lr=0.01)
    optimizer = torch.optim.SGD(groups)
    scheduler = SNRLayerLRScheduler(optimizer, r_target=0.2, r_min=0.1)

    applied = scheduler.step({"0": 0.1, "1": 0.8})
    assert applied == {"0": pytest.approx(0.005), "1": pytest.approx(0.01)}
    assert [group["lr"] for group in optimizer.param_groups] == [
        pytest.approx(0.005),
        pytest.approx(0.01),
    ]


def test_unmapped_groups_are_not_changed():
    parameter = nn.Parameter(torch.ones(1))
    optimizer = torch.optim.SGD([parameter], lr=0.123)
    scheduler = SNRLayerLRScheduler(optimizer)
    assert scheduler.step({"other": 0.0}) == {}
    assert optimizer.param_groups[0]["lr"] == 0.123
