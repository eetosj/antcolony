"""Exploratory null ensemble. Consult trail-design.md before interpreting."""

from __future__ import annotations

import json

import cupy as cp
import numpy as np
from connectome import load
from inputs import RESULTS
from trail import (
    CALIBRATION_SEED,
    NULL_SEED,
    TRIAL_SEED,
    Brain,
    contrast,
    fit,
    run,
    scramble,
)


def challenge(x):
    return 5 * np.sin(2 * np.pi * x / 75 + 0.8) + 2.5 * np.sin(2 * np.pi * x / 45)


def short(result):
    return {
        k: v for k, v in result.items() if k not in ("inside", "advance", "worker_0_xy_every_0.1s")
    }


def evaluate(dataset):
    counts, info = load(dataset)
    rng = np.random.default_rng(CALIBRATION_SEED)
    train = rng.uniform(0, 1, (64, 2))
    train[:4] = [[0, 0], [1, 1], [1, 0], [0, 1]]
    test = rng.uniform(0, 1, (64, 2))
    expected = contrast(test)
    reports = []
    first = json.loads((RESULTS / f"{dataset}-trail.json").read_text())
    for seed in [None, *range(NULL_SEED, NULL_SEED + 10)]:
        row = {"seed": seed}
        if seed is None:
            b = Brain(counts, info)
        else:
            null, row["scramble"] = scramble(counts, info["nt"], seed)
            b = Brain(null, info)
            del null
        training = b.stationary(train)
        held_out = b.stationary(test)
        c = fit(training, contrast(train))
        sigma = 0.05 * np.sqrt(np.mean(training**2, axis=0))
        err = held_out @ c - expected
        mse = float(err @ err / len(err))
        # Conditional expected MSE for independent zero-mean channel noise.
        row["static_rmse"] = float(np.sqrt(mse))
        row["static_relative_rmse"] = float(np.sqrt(mse + (sigma * c) @ (sigma * c)))
        row["static_absolute_rmse"] = {
            str(s): float(np.sqrt(mse + s * s * (c @ c))) for s in (1e-6, 1e-5)
        }
        if seed is None:
            row["lower_speed"] = short(run(b, "lower_speed", c, speed=13.2))
            row["direct_challenge"] = short(
                run(None, "direct", course=challenge, seed=TRIAL_SEED + 1)
            )
        nominal = run(b, "nominal", c)
        if seed in (None, NULL_SEED):
            name = "calibrated" if seed is None else "null_refit"
            previous = first["trail"][name]
            assert (
                previous["inside"] == nominal["inside"]
                and previous["advance"] == nominal["advance"]
            )
        row["nominal"] = short(nominal)
        row["challenge"] = short(
            run(b, "challenge", c, course=challenge, readout_sigma=sigma, seed=TRIAL_SEED + 1)
        )
        reports.append(row)
        print(
            dataset,
            seed,
            round(row["static_rmse"], 4),
            row["nominal"]["successes"],
            row["challenge"]["successes"],
            flush=True,
        )
        del b
        cp.get_default_memory_pool().free_all_blocks()
    (RESULTS / f"{dataset}-robustness.json").write_text(
        json.dumps(reports, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    for dataset in ("male", "fafb"):
        evaluate(dataset)
