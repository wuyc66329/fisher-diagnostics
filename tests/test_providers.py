import pytest
import torch
from torch import nn

from fisher_diagnostics import Diagnostics


def test_gradient_provider_works_with_sgd():
    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    diagnostic = Diagnostics(model, every=1)
    loss = model(torch.ones(2, 2)).sum()
    loss.backward()
    snapshot = diagnostic.step(0)
    optimizer.step()
    assert snapshot
    assert set(diagnostic.latest()) == {"weight", "bias"}


def test_adam_provider_reads_state_after_optimizer_step():
    model = nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    diagnostic = Diagnostics(model, optimizer=optimizer, provider="adam", every=1)

    loss = model(torch.ones(2, 2)).sum()
    loss.backward()
    with pytest.raises(RuntimeError, match="after optimizer.step"):
        diagnostic.step(0)
    optimizer.step()
    optimizer.zero_grad()  # Adam provider no longer needs .grad.
    snapshot = diagnostic.step(0)
    assert snapshot
    assert all(record.snr == pytest.approx(1.0) for record in snapshot)


def test_adam_provider_requires_optimizer():
    with pytest.raises(ValueError, match="requires optimizer"):
        Diagnostics(nn.Linear(1, 1), provider="adam")
