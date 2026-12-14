"""Short development sweep on aggregate targets. Keep the final seeds out of this module."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from colony.protocols import write_json
from colony.world.evaluation import junction_population, track_population

TARGETS = {
    "speed": 17.68091,
    "turn": 21.18403,
    "speed_p95": 31.75773,
    "turn_p95": 72.46633,
    "drink": 72.0,
    "shallow": 126 / 192,
}
SCALES = {
    "speed": 1.5,
    "turn": 1.3,
    "speed_p95": 3.5,
    "turn_p95": 8.0,
    "drink": 9.0,
    "shallow": 0.04,
}


def evaluate(values):
    noise, burst, edge, flank = values
    config = {
        "physics": {"lateral": 1.2, "touch": 2.3, "flank": flank},
        "baseline": {
            "cruise": 18.5,
            "speed_sigma": 0.39,
            "noise": noise,
            "noise_tau": 0.18,
            "wall_gain": 10.0,
            "edge_gain": edge,
            "edge_tau": 0.18,
            "reversal_rate": 0.018,
            "burst": burst,
        },
        "variation": {"speed": 0.225, "turn": 0.117, "drink": 0.20},
    }
    # Paired development seeds across candidates.
    track = track_population(config, 90121, 36, 3, 120)["summary"]
    junction = junction_population(config, 150201, "asymmetric", False, 640)
    metrics = {
        "speed": track["speed_mm_s"]["median"],
        "turn": track["turn_deg"]["median"],
        "speed_p95": track["speed_mm_s"]["within_worker_p95"]["median"],
        "turn_p95": track["turn_deg"]["within_worker_p95"]["median"],
        "drink": track["drinking_s"]["median"],
        "shallow": junction["summary"]["first_fraction"],
    }
    fit = sum(((metrics[key] - target) / SCALES[key]) ** 2 for key, target in TARGETS.items())
    completion = junction["summary"]["completion"]
    fit += 100 * max(0.0, 0.94 - completion)
    return dict(
        parameters=config,
        metrics=metrics,
        loss=fit,
        completion=completion,
        mirrored=[row["first_fraction"] for row in junction["mirrors"]],
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=3)
    cli.add_argument("--output", type=Path, default=Path(".colony/calibration.json"))
    args = cli.parse_args()
    settings = list(product([1.8, 1.95, 2.1], [0.0, 0.28, 0.55], [12.0, 16.0], [2.0, 2.8]))
    settings.append((2.1, 0.0, 0.0, 2.0))
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = []
        for i, row in enumerate(pool.map(evaluate, settings)):
            print(i, settings[i], round(row["loss"], 3), flush=True)
            rows.append(row)
    best = min(rows, key=lambda r: r["loss"])
    write_json(
        args.output,
        dict(
            target=TARGETS,
            scales=SCALES,
            rows=rows,
            best=best,
            tracking={"seed": 90121, "workers": 36, "visits": 3, "seconds": 120},
            fork={"seed": 150201, "workers": 640, "surface": "clean"},
        ),
    )


if __name__ == "__main__":
    main()
