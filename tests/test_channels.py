import numpy as np
import pytest

from fisher_diagnostics.channels import ChannelSnapshot, snr_proxy, snr_verdict


def test_perfectly_deterministic_moments_have_unit_snr():
    assert snr_proxy(np.array([1.0, -2.0]), np.array([1.0, 4.0])) == pytest.approx(1.0)


def test_zero_signal_and_zero_noise_map_to_zero():
    assert snr_proxy(0.0, 0.0) == 0.0


def test_known_snr_value():
    # signal = 4, variance = 1, hence r = 4 / 5.
    assert snr_proxy(np.array([2.0]), np.array([5.0])) == pytest.approx(0.8)


def test_small_negative_roundoff_variance_is_clamped():
    value = snr_proxy(np.array([1e-8]), np.array([1e-16 - 1e-30]))
    assert value == pytest.approx(1.0)


def test_shape_and_moment_validation():
    with pytest.raises(ValueError, match="Shape mismatch"):
        snr_proxy(np.zeros(2), np.zeros(3))
    with pytest.raises(ValueError, match="non-negative"):
        snr_proxy(np.zeros(1), -np.ones(1))
    with pytest.raises(ValueError, match="finite"):
        snr_proxy(np.nan, 0.0)


def test_verdict_thresholds():
    assert snr_verdict(0.3) == "healthy"
    assert snr_verdict(0.15) == "watch"
    assert snr_verdict(0.05) == "degraded"


def test_theory_channel_container_does_not_infer_values():
    snapshot = ChannelSnapshot(t1=1.0, t2=2.0, t3=3.0, t_diff=4.0, step=9)
    assert snapshot.as_dict()["t_diff"] == 4.0
    assert snapshot.step == 9
