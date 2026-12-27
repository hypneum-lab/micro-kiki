"""Regression tests for the theoretical SNN activity-count estimate."""

from __future__ import annotations

import json

from scripts.energy_bench import estimate_activity_proxy, main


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


def test_cli_writes_activity_proxy_without_energy_fields(tmp_path) -> None:
    output_path = tmp_path / "energy-bench.json"

    main(["--model-params", "7000000000", "--output", str(output_path)])

    payload = json.loads(output_path.read_text())
    assert payload["spike_to_dense_proxy_ratio"] == 0.6
    assert payload["dense_flops_assumed"] == 2 * 7e9 * 2048
    assert payload["snn_synops_assumed"] == 0.3 * 7e9 * 4 * 2048
    assert "energy_ratio" not in payload
    assert "snn_energy_saving_pct" not in payload
