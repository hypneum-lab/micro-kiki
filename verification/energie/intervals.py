"""Recompute NH-81 paired bootstrap intervals from raw windows, independently of analyze.py."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def load(path):
    raw = path.read_bytes()
    print(path.parent.name, path.name, hashlib.sha256(raw).hexdigest())
    if path.suffix == ".jsonl":
        return [json.loads(row) for row in raw.splitlines()]
    return json.loads(raw)


def require(condition):
    if not condition:
        raise ValueError("Invalid pair or block structure")


def estimate(costs, draws):
    dense, spike = np.asarray(costs).T
    require(np.isfinite(costs).all() and np.min(costs) > 0)
    lr = np.log(dense) - np.log(spike)
    change = spike - dense
    limits = [0.025, 0.975]
    ratio = np.exp(lr[draws].mean(axis=1))
    delta = change[draws].mean(axis=1)
    return np.array([np.exp(lr.mean()), *np.quantile(ratio, limits),
                     change.mean(), *np.quantile(delta, limits)])


def verify(root):
    rows = load(root / "measure.jsonl")
    blocks = load(root / "summary.json")["blocks"]
    require(set(blocks) == {w + "_" + p for w in ["W1", "W2"] for p in ["fused", "event"]})
    for key, block in blocks.items():
        w, p = key.split("_")
        records = [r for r in rows if r["kind"] in {"run", "rest"} and
                   r["workload"] == w and r["path"] == p]
        require(len(records) == 37)
        costs = [[], []]
        for j in range(12):
            idle, first, second = records[3*j:3*j+3]
            require(idle["kind"] == "rest" and first["kind"] == second["kind"] == "run")
            require(idle["pair"] == first["pair"] == second["pair"] == j)
            require(first["tokens"] == second["tokens"] > 0)
            arms = {r["arm"]: r for r in [first, second]}
            require(set(arms) == {"dense", p})
            watts = idle["gpu_j"] / idle["dur_s"]
            for ane in [0, 1]:
                costs[ane].append([(r["gpu_j"] + ane*r["ane_j"] - watts*r["dur_s"])
                                   / r["tokens"] for r in (arms["dense"], arms[p])])
        draws = np.random.default_rng(0).integers(0, 12, size=(10000, 12))
        s = block["stats"]
        expected = [s["R_hat"], *s["R_ci95"], s["diff_j_per_tok_mean"], *s["diff_ci95"]]
        for ane in [1, 0]:
            result = estimate(costs[ane], draws)
            if ane:
                np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)
            if w == "W1":
                result[3:] *= 256
            print(key, "GPU+ANE" if ane else "GPU", *(f"{v:.8f}" for v in result))


print(sys.version.split()[0], np.__version__, "seed 0, draws 10000 x 12")
print("ratio, low, high, spiking - dense J (W1 per 256 generated, W2 per token), low, high")
for folder in ["nh81", "nh81-m3pro"]:
    verify(Path(sys.argv[1]) / "results" / folder)
print("8 blocks, 48 archived statistics matched")
