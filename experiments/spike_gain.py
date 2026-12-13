"""Prespecified exploratory contact gain and activity-tail sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from inputs import RESULTS
from spike_replay import Solver, build
from spike_transfer import load_system, train

GAINS = [0.35, 0.42, 0.50, 0.595, 0.707, 0.84, 1.0]
CONDITIONS = {
    "sugar_100": [("sugar", 100)],
    "sugar_200": [("sugar", 200)],
    "bitter": [("bitter", 200)],
    "water": [("water", 200)],
    "sugar_bitter": [("sugar", 200), ("bitter", 200)],
    "dm1": [("dm1", 200)],
    "olfactory_L": [("olfactory_L", 20)],
}


def run(dataset, func, output):
    graph, cells, meta = load_system(dataset)
    rows = []
    for name, pairs in CONDITIONS.items():
        selections = [(cells[k], hz) for k, hz in pairs]
        stimulus = np.concatenate([ids for ids, hz in selections])
        solver = Solver(func, graph, stimulus, ticks=4000, capacity=1200000)
        trials = [train(selections, 1000, 591218 + r) for r in range(3)]
        for gain in GAINS:
            parts = []
            for j, (t, i) in enumerate(trials):
                dt, dst, stats, ms = solver.run(t, i, gain)
                bins = np.bincount(dt // 1000, minlength=4)
                early = np.bincount(dst[dt < 2000], minlength=graph.shape[0])
                counts = {
                    k: int(early[cells[k]].sum())
                    for k in ("MN9", "KC", "MBON", "DN", "DNa02_L", "DNa02_R", "legs", "EPG")
                    if k in cells
                }
                parts.append(
                    {
                        "seed": 591218 + j,
                        "n_in": len(t),
                        "spikes_each_100ms": bins.tolist(),
                        "first_200ms": counts,
                        "edge_visits": stats[0],
                        "ms": round(ms, 5),
                    }
                )
            row = {"name": name, "inputs": pairs, "gain": gain, "trials": parts}
            rows.append(row)
            print(
                dataset,
                name,
                gain,
                "MN9",
                [p["first_200ms"]["MN9"] for p in parts],
                "spikes",
                np.median([p["spikes_each_100ms"] for p in parts], axis=0).astype(int).tolist(),
                flush=True,
            )
    (output / (dataset + "-gain.json")).write_text(
        json.dumps({"metadata": meta, "runs": rows}, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--datasets", nargs="+", choices=["male", "fafb"], default=["fafb", "male"])
    cli.add_argument("--output", type=Path, default=RESULTS)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    f = build()
    for data in args.datasets:
        run(data, f, args.output)
