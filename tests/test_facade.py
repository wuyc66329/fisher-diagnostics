import json

import torch
from torch import nn

from fisher_diagnostics import Diagnostics, layer_parameter_groups


def test_early_and_tail_intervals():
    diagnostic = Diagnostics(
        nn.Linear(1, 1), every=10, warmup_frac=0.2, tail_every=50, total_steps=100
    )
    assert diagnostic.interval_for(0) == 10
    assert diagnostic.interval_for(19) == 10
    assert diagnostic.interval_for(20) == 50
    assert diagnostic.interval_for(99) == 50


def test_diagnose_only_does_not_change_optimizer():
    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.123)
    diagnostic = Diagnostics(model, mode="diagnose_only", every=1)
    loss = model(torch.ones(1, 2)).sum()
    loss.backward()
    diagnostic.step(0)
    optimizer.step()
    assert optimizer.param_groups[0]["lr"] == 0.123


def test_intervention_requires_named_groups():
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    try:
        Diagnostics(model, optimizer=optimizer, mode="intervene")
    except ValueError as error:
        assert "layer_parameter_groups" in str(error)
    else:
        raise AssertionError("Expected ValueError")


def test_report_persists_history_and_grouping(tmp_path):
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
    optimizer = torch.optim.SGD(layer_parameter_groups(model, lr=0.1))
    diagnostic = Diagnostics(model, optimizer=optimizer, every=1)
    loss = model(torch.ones(1, 2)).sum()
    loss.backward()
    diagnostic.step(0)
    paths = diagnostic.report(tmp_path)
    assert all(path.exists() for path in paths.values())
    metadata = json.loads(paths["metadata"].read_text())
    assert metadata["mode"] == "diagnose_only"
    assert set(metadata["groups"]) == {"0", "1"}
