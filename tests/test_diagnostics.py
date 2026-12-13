import torch
from torch import nn

from fisher_diagnostics import SNRDiagnostic


def test_update_collects_layer_history_without_mutating_gradient():
    model = nn.Linear(1, 1, bias=False)
    diagnostic = SNRDiagnostic(model, beta=0.5)

    model.weight.grad = torch.tensor([[1.0]])
    first = diagnostic.update(step=1)
    assert first[0].layer == "weight"
    assert first[0].snr == 1.0
    assert model.weight.grad.item() == 1.0

    model.weight.grad = torch.tensor([[3.0]])
    second = diagnostic.update(step=2)
    assert 0.0 < second[0].snr < 1.0
    assert diagnostic.latest()["weight"] == second[0].snr
    assert len(diagnostic.history) == 2


def test_state_dict_round_trip():
    model = nn.Linear(2, 1)
    model.weight.grad = torch.ones_like(model.weight)
    model.bias.grad = torch.ones_like(model.bias)
    diagnostic = SNRDiagnostic(model)
    diagnostic.update(step=4)

    restored = SNRDiagnostic(model)
    restored.load_state_dict(diagnostic.state_dict())
    assert restored.latest() == diagnostic.latest()
    assert restored._updates == 1


def test_no_gradient_has_actionable_error():
    model = nn.Linear(1, 1)
    diagnostic = SNRDiagnostic(model)
    try:
        diagnostic.update()
    except RuntimeError as error:
        assert "after backward()" in str(error)
    else:
        raise AssertionError("Expected RuntimeError")
