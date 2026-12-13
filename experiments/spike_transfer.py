"""Evaluate channel availability and load in signed whole-connectome stress tests."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.feather as pf
import scipy.sparse as sp
from connectome import load
from inputs import RESULTS, SOURCES
from spike_replay import MN9, SUGAR, Solver, build, reference_graph


def versioned_graph(counts, ids, nt):
    nodes, ext = reference_graph("783")
    index = np.searchsorted(ids, nodes)
    np.testing.assert_array_equal(ids[index], nodes)
    x = ext.tocoo(copy=False)
    signed = sp.csr_matrix((x.data, (index[x.row], index[x.col])), shape=counts.shape)
    del x, ext
    signed.sort_indices()
    expected = counts.T.tocsr()
    np.testing.assert_array_equal(signed.indptr, expected.indptr)
    np.testing.assert_array_equal(signed.indices, expected.indices)
    np.testing.assert_array_equal(np.abs(signed.data), expected.data)
    signs = np.where(np.isin(nt, ["gaba", "histamine", "glutamate"]), -1, 1)
    mismatch = np.sign(signed.data) != np.repeat(signs, np.diff(signed.indptr))
    return signed, {
        "signed_783_cells": len(nodes),
        "mismatched_absolute_pairs": 0,
        "sign_diff_vs_top_pairs": int(mismatch.sum()),
        "sign_diff_vs_top_contacts": int(expected.data[mismatch].sum()),
    }


def male_graph(counts, nt):
    outgoing = counts.T.tocsr()
    signs = np.where(np.isin(nt, ["gaba", "histamine", "glutamate"]), -1, 1).astype(np.int32)
    outgoing.data *= np.repeat(signs, np.diff(outgoing.indptr))
    return outgoing, {"sign": "-1 for gaba, histamine, glutamate and +1 otherwise"}


def populations(dataset, info):
    cat, cell, hemi, sc, ids = (info[k] for k in ("category", "cell", "hemi", "sc", "ids"))
    mn9 = "MN9" if dataset == "male" else "CB0701"
    groups = {
        "sugar": cell == "LB3c",
        "water": cell == "LB3a",
        "bitter": np.isin(cell, ["LB1a", "LB1b", "LB1c", "LB1d"]),
        "dm1": cell == "ORN_DM1",
        "olfactory": cat == "olfactory",
        "sensory": np.isin(sc, ["sensory", "ol_sensory", "cb_sensory", "vnc_sensory"]),
        "MN9": cell == mn9,
        "DN": np.isin(sc, ["descending_neuron", "descending"]),
        "KC": cat == "Kenyon_Cell",
        "MBON": cat == "MBON",
        "DAN": cat == "DAN",
        "CX": cat == "CX",
    }
    if dataset == "male":
        a = pf.read_table(
            SOURCES["male"]["labels"].path(), columns=["bodyId", "flywireType", "subclass"]
        )
        order = np.argsort(a["bodyId"].to_numpy())
        pos = order[np.searchsorted(a["bodyId"].to_numpy()[order], ids)]
        np.testing.assert_array_equal(a["bodyId"].to_numpy()[pos], ids)
        assert np.all(a["flywireType"].to_numpy()[pos[groups["MN9"]]] == "CB0701")
        legs = a["subclass"].to_numpy()[pos]
        groups["legs"] = (sc == "vnc_motor") & np.isin(legs, ["fl", "ml", "hl"])
        for leg in ["fl", "ml", "hl"]:
            groups[leg] = groups["legs"] & (legs == leg)
    else:
        assert MN9 in ids[groups["MN9"]]
    for name in [
        "DNa01",
        "DNa02",
        "DNg13",
        "DNa03",
        "PFL3",
        "EPG",
        "DM1_lPN",
        "PFNd",
        "PFNv",
        "PEG",
        "hDeltaB",
        "PEN_a(PEN1)",
        "PEN_b(PEN2)",
        "Delta7",
        "FC2A",
        "FC2B",
        "FC2C",
    ]:
        groups[name] = cell == name
    for name in (
        "MN9",
        "dm1",
        "olfactory",
        "PFL3",
        "DNa01",
        "DNa02",
        "DNg13",
        "DNa03",
        "legs",
        "fl",
        "ml",
        "hl",
    ):
        if name in groups:
            for side in "LR":
                groups[name + "_" + side] = groups[name] & (hemi == side)
    return {k: np.flatnonzero(m) for k, m in groups.items()}


def load_system(dataset):
    counts, info = load(dataset)
    cells = populations(dataset, info)
    meta = {"dataset": dataset, "groups": {k: len(v) for k, v in cells.items()}}
    if dataset == "male":
        graph, details = male_graph(counts, info["nt"])
    else:
        graph, details = versioned_graph(counts, info["ids"], info["nt"])
        meta["sugar630_mapped_types"] = dict(
            Counter(info["cell"][np.isin(info["ids"], SUGAR)].tolist())
        )
    meta.update(details)
    for name in ("sugar", "bitter", "water", "dm1", "olfactory"):
        ids = cells[name]
        wt = np.asarray(graph[ids].sum(axis=1)).ravel()
        meta[name + "_row_sign_counts"] = {
            "positive": int((wt > 0).sum()),
            "negative": int((wt < 0).sum()),
            "zero": int((wt == 0).sum()),
        }
    plastic = graph[cells["KC"]][:, cells["MBON"]]
    meta["KC_to_MBON"] = {
        "pairs": plastic.nnz,
        "contacts": int(np.abs(plastic.data).sum()),
        "KC_with_edges": int(np.count_nonzero(np.diff(plastic.indptr))),
        "MBON_with_edges": len(np.unique(plastic.indices)),
    }
    return graph, cells, meta


def train(groups, ticks, seed):
    # Independent Bernoulli events in each tick via the geometric waiting time.
    samples = []
    for j, (indices, hz) in enumerate(groups):
        if not (0 < hz <= 10000):
            raise ValueError("Invalid stimulus rate")
        rng = np.random.default_rng([seed, j])
        # Stream independent interevent intervals across flattened cell-time bins.
        stop = len(indices) * ticks
        start = -1
        while start < stop:
            expect = (stop - start) * hz / 1e4
            count = int(expect + 8 * np.sqrt(expect) + 20)
            t = start + np.cumsum(rng.geometric(hz / 1e4, count))
            start = t[-1]
            t = t[t < stop]
            samples.append((t % ticks, indices[t // ticks]))
    if not samples:
        return np.empty(0, np.int32), np.empty(0, np.int32)
    return tuple(np.concatenate(x).astype(np.int32) for x in zip(*samples))


def workloads():
    yield "silent", [], 10000, 1
    for level in (100, 200):
        yield "sugar_" + str(level), [("sugar", level)], 10000, 5
    for name in ("bitter", "water"):
        yield name, [(name, 200)], 10000, 5
        yield "sugar_" + name, [("sugar", 200), (name, 200)], 10000, 5
    for name in ("dm1", "PFL3"):
        for side in "LR":
            yield name + "_" + side, [(name + "_" + side, 200)], 10000, 5
    for name, levels in [
        ("olfactory_L", (20, 100)),
        ("olfactory_R", (20, 100)),
        ("sensory", (1, 5, 20)),
    ]:
        for level in levels:
            yield name + "_" + str(level), [(name, level)], 2500, 3


def run(dataset, func, output):
    graph, cells, meta = load_system(dataset)
    rows = []
    for name, groups, ticks, repeats in workloads():
        stimuli = [(cells[k], hz) for k, hz in groups]
        if any(len(ids) == 0 for ids, hz in stimuli):
            raise ValueError("Missing drive population")
        clamp = [int(i) for ids, _ in stimuli for i in ids]
        assert len(clamp) == len(set(clamp))
        solver = Solver(func, graph, clamp, ticks=ticks, capacity=1500000)
        data = []
        for rep in range(repeats):
            seed = 195611 + rep
            t, i = train(stimuli, ticks, seed)
            try:
                dt, dst, (edges, updates, due), ms = solver.run(t, i)
            except OverflowError:
                data.append({"seed": seed, "capacity_exceeded": True})
                break
            sp = np.bincount(dst, minlength=graph.shape[0])
            group_counts = {
                k: int(sp[v].sum())
                for k, v in cells.items()
                if k not in ("olfactory", "dm1", "sensory")
            }
            data.append(
                {
                    "seed": seed,
                    "input_spikes": len(t),
                    "downstream_spikes": len(dt),
                    "edges": edges,
                    "updates": updates,
                    "due": due,
                    "active": int(np.count_nonzero(sp)),
                    "ms": round(ms, 5),
                    "spike_counts": group_counts,
                }
            )
        row = {
            "name": name,
            "inputs": groups,
            "seconds": ticks / 1e4,
            "clamped": len(clamp),
            "trials": data,
        }
        rows.append(row)
        if "ms" in data[-1]:

            def med(f, row=row, data=data):
                return np.median([f(r) / row["seconds"] for r in data])

            print(
                dataset,
                name,
                round(med(lambda r: r["ms"]), 1),
                "ms/s",
                int(med(lambda r: r["downstream_spikes"])),
                "sp/s",
                " ".join(
                    k + "=" + str(int(med(lambda r, k=k: r["spike_counts"][k])))
                    for k in ("MN9", "DN", "DNa02_L", "DNa02_R", "KC", "legs_L", "legs_R")
                    if k in cells
                ),
                flush=True,
            )
        else:
            print(dataset, name, "Activity cap", flush=True)
    (output / (dataset + "-spikes.json")).write_text(
        json.dumps({"metadata": meta, "runs": rows}, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--datasets", nargs="+", choices=["male", "fafb"], default=["male", "fafb"])
    cli.add_argument("--output", type=Path, default=RESULTS)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    f = build()
    for data in args.datasets:
        run(data, f, args.output)
