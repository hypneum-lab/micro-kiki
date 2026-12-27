"""Recalculate pair-level NH-81 energy deltas and mean break-even fractions."""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
from pathlib import Path


def load_measurements(path: Path) -> tuple[list[dict], str]:
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line]
    return rows, hashlib.sha256(raw).hexdigest()


def rest_is_valid(row: dict) -> bool:
    if row.get("busy_python") or row.get("foreign_gpu_pids"):
        return False
    if row.get("rest_rule") == "m3pro":
        watts = row["gpu_j"] / row["dur_s"]
        return 0 <= watts <= row["rest_max_w"] and 0 <= row["load1"] <= row["load_max"]
    return 0 <= row["gpu_util_mean"] <= 10 and row.get("gpu_util_max", 0) >= 0


def energy_per_256(rows: list[dict], pair: int, path: str) -> tuple[float, float]:
    rest_rows = {
        row["pair"]: row
        for row in rows
        if row.get("kind") == "rest" and row.get("workload") == "W1" and row.get("path") == path
    }
    run_rows = [
        row for row in rows
        if row.get("kind") == "run" and row.get("workload") == "W1"
        and row.get("path") == path and row.get("pair") == pair
    ]
    arms = {row["arm"]: row for row in run_rows}
    if set(arms) != {"dense", path} or pair not in rest_rows or pair + 1 not in rest_rows:
        raise ValueError(f"Incomplete W1 pair {path}/{pair}")
    if not rest_is_valid(rest_rows[pair]) or not rest_is_valid(rest_rows[pair + 1]):
        raise ValueError(f"Rejected rest window in {path}/{pair}")
    dense, spike = arms["dense"], arms[path]
    if dense["tokens"] != spike["tokens"] or dense["tokens"] % 256:
        raise ValueError(f"Token count mismatch in {path}/{pair}")
    rest_w = rest_rows[pair]["gpu_j"] / rest_rows[pair]["dur_s"]

    def net_j_per_generation(row: dict) -> float:
        net_j = row["gpu_j"] - rest_w * row["dur_s"]
        return net_j / (row["tokens"] / 256)

    return net_j_per_generation(dense), net_j_per_generation(spike)


def main(root: Path) -> None:
    for folder in ("nh81", "nh81-m3pro"):
        path = root / "results" / folder / "measure.jsonl"
        rows, digest = load_measurements(path)
        print(f"{folder} measure.jsonl sha256={digest}")
        for mode in ("fused", "event"):
            pairs = [energy_per_256(rows, index, mode) for index in range(12)]
            dense = statistics.mean(pair[0] for pair in pairs)
            spiking = statistics.mean(pair[1] for pair in pairs)
            delta = spiking - dense
            reduction = 100 * delta / spiking
            # This is the reduction in the measured spiking mean needed for
            # equality with dense, for this fixed request shape and GPU rail.
            print(
                f"W1 {mode}: n={len(pairs)}"
                f" dense={dense:.6f} J/256 output tokens"
                f" spiking={spiking:.6f} J/256 output tokens"
                f" delta={delta:+.6f} J"
                f" additional_vs_dense={100 * delta / dense:.2f}%"
                f" required_spiking_reduction_for_parity={reduction:.2f}%"
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
