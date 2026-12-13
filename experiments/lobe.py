"""Follow-up to spike_gain. Change a specified class of synapses only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from inputs import COMPILED, RESULTS
from spike_replay import Solver, build
from spike_transfer import load_system, train

TREATMENTS = ["native", "ach_pn_15", "ach_pn_0", "positive_pn_15", "positive_local_pn_15"]


def conditions(graph, cat, nt):
    ln = np.flatnonzero(cat == "ALLN")
    pn = cat == "ALPN"
    rows = np.repeat(ln, np.diff(graph.indptr)[ln])
    p = np.concatenate([np.arange(graph.indptr[i], graph.indptr[i + 1]) for i in ln])
    targets = graph.indices[p]
    positive = graph.data[p] > 0
    known = nt[rows] == "acetylcholine"
    for key in TREATMENTS:
        limit = known if key.startswith("ach") else positive
        target = pn[targets]
        if key == "positive_local_pn_15":
            target |= cat[targets] == "ALLN"
        selected = p[limit & target] if key != "native" else p[:0]
        if key == "native":
            yield key, graph, 1.0, {"pairs": 0, "contacts": 0}
        else:
            # Exact rational rescaling. Preserve integer aggregation on delivery.
            adjusted = graph.copy()
            adjusted.data *= 20
            multiplier = 0 if key.endswith("_0") else 3
            adjusted.data[selected] = graph.data[selected] * multiplier
            change = {
                "pairs": len(selected),
                "contacts": int(np.abs(graph.data[selected]).sum()),
                "presynaptic_neurons": len(np.unique(rows[limit & target])),
                "negative_pairs": int((graph.data[selected] < 0).sum()),
            }
            yield key, adjusted, 0.05, change
            del adjusted


def run(dataset, func, output):
    graph, cells, meta = load_system(dataset)
    with np.load(COMPILED / (dataset + "-labels.npz"), allow_pickle=False) as a:
        cat, nt, typ = (a[k] for k in ("category", "nt", "cell"))
    odors = {"DM1": np.flatnonzero(typ == "ORN_DM1"), "VA2": np.flatnonzero(typ == "ORN_VA2")}
    records = []
    for key, w, factor, change in conditions(graph, cat, nt):
        trials = []
        states = []
        for name, ids in odors.items():
            solver = Solver(func, w, ids, ticks=4000, capacity=1200000)
            for j in range(3):
                seed = 682506 + j
                t, i = train([(ids, 200)], 1000, seed)
                dt, dst, _stats, ms = solver.run(t, i, gain=factor)
                early = np.bincount(dst[dt < 2000], minlength=graph.shape[0])
                kc = early[cells["KC"]] > 0
                states.append(kc)
                tail = dst[dt >= 3000]
                groups = {
                    k: int(early[cells[k]].sum())
                    for k in ("KC", "MBON", "DN", "DNa02_L", "DNa02_R", "legs", "MN9")
                    if k in cells
                }
                trials.append(
                    {
                        "name": name,
                        "seed": seed,
                        "inputs": len(t),
                        "active_KC_share": float(kc.mean()),
                        "spikes_each_100ms": np.bincount(dt // 1000, minlength=4).tolist(),
                        "first_200ms": groups,
                        "tail_ALLN": int((cat[tail] == "ALLN").sum()),
                        "tail_ALPN": int((cat[tail] == "ALPN").sum()),
                        "ms": round(ms, 5),
                    }
                )
        overlap = [
            float((a & b).sum() / (a | b).sum()) if (a | b).any() else None
            for a, b in zip(states[:3], states[3:])
        ]
        records.append(
            {"name": key, "changes": change, "trials": trials, "paired_jaccard": overlap}
        )
        print(
            dataset,
            key,
            "late",
            [t["spikes_each_100ms"][-1] for t in trials],
            "KC",
            round(np.mean([t["active_KC_share"] for t in trials]), 3),
            "overlap",
            overlap,
            flush=True,
        )
    (output / (dataset + "-lobe.json")).write_text(
        json.dumps({"metadata": meta, "runs": records}, indent=2, allow_nan=False) + "\n"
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
