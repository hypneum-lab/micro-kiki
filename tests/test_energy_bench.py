"""Regression tests for the theoretical SNN activity-count estimate."""

from __future__ import annotations

from scripts.energy_bench import estimate_activity_proxy


def test_activity_proxy_does_not_claim_energy_savings() -> None:
    result = estimate_activity_proxy(
        model_params=7e9,
        seq_len=2048,
        spike_rate=0.3,
        timesteps=4,
    )

    assert result.spike_to_dense_proxy_ratio == 0.6
    assert result.dense_flops_assumed == 2 * 7e9 * 2048
    assert result.snn_synops_assumed == 0.3 * 7e9 * 4 * 2048
    assert not hasattr(result, "snn_energy_saving_pct")
    assert not hasattr(result, "energy_ratio")
