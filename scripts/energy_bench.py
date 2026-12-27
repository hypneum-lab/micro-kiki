"""Assumption-based activity-count proxy; not an energy benchmark.

Story-32 implementation. Computes:
- Dense ANN FLOPs: 2 * params * seq_len
- SNN ops: spike_rate * params * timesteps * seq_len
- Spike-to-dense proxy ratio: assumed SNN synaptic events / dense FLOPs

CLI usage::

    uv run python scripts/energy_bench.py \
        --model-params 7e9 --spike-rate 0.3 --timesteps 4

Output: ``results/energy-bench.json`` with explicitly assumed counts. The
ratio is not an energy estimate and is not portable across hardware.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ActivityProxyEstimate:
    """Assumption-based activity counts with no energy interpretation."""

    model_params: float
    seq_len: int
    spike_rate: float
    timesteps: int
    dense_flops_assumed: float
    snn_synops_assumed: float
    spike_to_dense_proxy_ratio: float
    timestamp: str

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_activity_proxy(
    model_params: float,
    seq_len: int = 2048,
    spike_rate: float = 0.3,
    timesteps: int = 4,
) -> ActivityProxyEstimate:
    """Estimate a spike-activity proxy beside a dense FLOP proxy.

    This is not an energy estimate. FLOPs and synaptic events have different
    hardware costs, and this calculation omits memory traffic, membrane work,
    platform, kernel, and runtime overhead.

    Parameters
    ----------
    model_params : float
        Total model parameters (e.g. 7e9 for 7B).
    seq_len : int
        Sequence length for the forward pass.
    spike_rate : float
        Average spike rate in (0, 1]. A lower value reduces the counted spike
        activity proxy only. Typical SNN values: 0.1-0.4.
    timesteps : int
        Number of SNN integration timesteps T.

    Returns
    -------
    ActivityProxyEstimate
        Assumption-based operation counts and their ratio. The ratio has no
        measured or portable energy interpretation.
    """
    if model_params <= 0:
        raise ValueError("model_params must be positive")
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    if not 0.0 < spike_rate <= 1.0:
        raise ValueError("spike_rate must be in (0, 1]")
    if timesteps <= 0:
        raise ValueError("timesteps must be positive")

    dense_flops = 2.0 * model_params * seq_len
    snn_synops = spike_rate * model_params * timesteps * seq_len
    proxy_ratio = snn_synops / dense_flops

    return ActivityProxyEstimate(
        model_params=model_params,
        seq_len=seq_len,
        spike_rate=spike_rate,
        timesteps=timesteps,
        dense_flops_assumed=dense_flops,
        snn_synops_assumed=snn_synops,
        spike_to_dense_proxy_ratio=proxy_ratio,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Theoretical spike-activity proxy; not an energy estimator"
    )
    parser.add_argument(
        "--model-params",
        type=float,
        required=True,
        help="Total model parameters (e.g. 7e9)",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=2048,
        help="Sequence length (default: 2048)",
    )
    parser.add_argument(
        "--spike-rate",
        type=float,
        default=0.3,
        help="Average spike rate in (0, 1] (default: 0.3)",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=4,
        help="SNN integration timesteps T (default: 4)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON path (default: results/energy-bench.json)",
    )
    args = parser.parse_args(argv)

    result = estimate_activity_proxy(
        model_params=args.model_params,
        seq_len=args.seq_len,
        spike_rate=args.spike_rate,
        timesteps=args.timesteps,
    )

    # Determine output path
    if args.output:
        out_path = Path(args.output)
    else:
        # Find project root (where pyproject.toml lives)
        script_dir = Path(__file__).resolve().parent
        project_root = script_dir.parent
        out_path = project_root / "results" / "energy-bench.json"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result.to_dict(), f, indent=2)

    # Also print to stdout
    print(json.dumps(result.to_dict(), indent=2))
    logger.info("Results written to %s", out_path)


if __name__ == "__main__":
    main()
