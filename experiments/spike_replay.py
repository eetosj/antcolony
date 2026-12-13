"""Check a CPU event solver against archived Shiu and Spiller example trials."""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from inputs import RESULTS, SHIU, SOURCES
from scipy import sparse

# Identifiers in the authors' example.ipynb at the revision in inputs.py.
SUGAR = [
    720575940624963786,
    720575940630233916,
    720575940637568838,
    720575940638202345,
    720575940617000768,
    720575940630797113,
    720575940632889389,
    720575940621754367,
    720575940621502051,
    720575940640649691,
    720575940639332736,
    720575940616885538,
    720575940639198653,
    720575940620900446,
    720575940617937543,
    720575940632425919,
    720575940633143833,
    720575940612670570,
    720575940628853239,
    720575940629176663,
    720575940611875570,
]
MN9 = 720575940660219265


def build():
    """Compile the local source for this experiment, without build-time downloads."""
    src = Path(__file__).with_name("spike_engine.cpp")
    compiler = shutil.which("g++")
    if not compiler:
        raise RuntimeError("The spike replay requires a C++17 compiler (g++ on Linux)")
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "solver.so"
        subprocess.run(
            [
                compiler,
                "-O3",
                "-Wall",
                "-Wextra",
                "-std=c++17",
                "-fPIC",
                "-shared",
                str(src),
                "-o",
                str(target),
            ],
            check=True,
        )
        lib = ct.CDLL(str(target))
    solve = lib.replay
    arr = np.ctypeslib.ndpointer
    i32 = arr(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
    u8 = arr(dtype=np.uint8, ndim=1, flags="C_CONTIGUOUS")
    i64 = arr(dtype=np.int64, ndim=1, flags="C_CONTIGUOUS")
    solve.argtypes = [
        ct.c_int,
        ct.c_int,
        i32,
        i32,
        i32,
        u8,
        ct.c_int,
        i32,
        i32,
        ct.c_int,
        i32,
        i32,
        i64,
        ct.c_double,
    ]
    solve.restype = ct.c_int
    return solve


class Solver:
    def __init__(self, func, outgoing, clamped, ticks=10000, capacity=500000):
        n = outgoing.shape[0]
        if not sparse.isspmatrix_csr(outgoing) or outgoing.shape != (n, n):
            raise ValueError("Square outgoing CSR required")
        outgoing.check_format(full_check=True)
        if (
            outgoing.nnz >= 2**31
            or n >= 2**31
            or not 1 <= ticks <= 100000
            or not 1 <= capacity < 2**31
        ):
            raise ValueError("Invalid trial dimensions")
        if outgoing.dtype != np.int32:
            raise TypeError("Expected int32 signed connection weights")
        if len(clamped) and (min(clamped) < 0 or max(clamped) >= n):
            raise ValueError("Invalid stimulus ids")
        self.clamped = np.zeros(n, np.uint8)
        self.clamped[list(clamped)] = 1
        self.n, self.ticks = n, ticks
        self.capacity = capacity
        self.buffers = [np.empty(capacity, np.int32) for _ in range(2)]
        self.stats = np.zeros(3, np.int64)
        self.graph = outgoing
        self.cpp = func

    def run(self, t, i, gain=1.0):
        if not 0.0 <= gain <= 10.0:
            raise ValueError("Invalid gain")
        if len(t) != len(i) or len(t) >= 2**31:
            raise ValueError("Input lengths")
        if len(i) and (
            np.min(t) < 0 or np.max(t) >= self.ticks or np.min(i) < 0 or np.max(i) >= self.n
        ):
            raise ValueError("Inputs out of range")
        t, i = (np.ascontiguousarray(v, dtype=np.int32) for v in (t, i))
        if not self.clamped[i].all():
            raise ValueError("Stimulus outside the clamped set")
        w = self.graph
        start = time.perf_counter_ns()
        count = self.cpp(
            self.n,
            self.ticks,
            w.indptr,
            w.indices,
            w.data,
            self.clamped,
            len(t),
            t,
            i,
            self.capacity,
            *self.buffers,
            self.stats,
            gain,
        )
        ms = (time.perf_counter_ns() - start) / 1e6
        if count == -1:
            raise OverflowError("Spike cap reached")
        if count < 0:
            raise RuntimeError("Exception in event solver")
        return (*[x[:count].copy() for x in self.buffers], self.stats.tolist(), ms)


def reference_graph(version):
    src = SOURCES["reference"]
    nodes = np.loadtxt(
        src["cells" + version].path(), dtype=np.int64, delimiter=",", skiprows=1, usecols=(0,)
    )
    assert len(np.unique(nodes)) == len(nodes)
    table = pq.ParquetFile(src["graph" + version].path())
    n = table.metadata.num_rows
    a, b, w = [np.empty(n, np.int32) for _ in range(3)]
    p = 0
    fields = [
        "Presynaptic_Index",
        "Postsynaptic_Index",
        "Excitatory x Connectivity",
        "Presynaptic_ID",
        "Postsynaptic_ID",
        "Connectivity",
    ]
    for batch in table.iter_batches(columns=fields, batch_size=250000):
        ix = slice(p, p + len(batch))
        for x, key in zip((a, b, w), fields[:3]):
            x[ix] = batch.column(key).to_numpy()
        if not (
            np.array_equal(nodes[a[ix]], batch.column(fields[3]).to_numpy())
            and np.array_equal(nodes[b[ix]], batch.column(fields[4]).to_numpy())
            and np.array_equal(np.abs(w[ix]), batch.column(fields[5]).to_numpy())
        ):
            raise ValueError("Endpoint or signed magnitude mismatch")
        p += len(batch)
    assert p == n
    graph = sparse.csr_matrix((w, (a, b)), shape=(len(nodes), len(nodes)))
    graph.sort_indices()
    assert graph.nnz == n
    return nodes, graph


def episodes(name, lookup):
    data = pq.read_table(SOURCES["reference"][name].path())
    trials, source, time_s = [data[k].to_numpy() for k in ("trial", "flywire_id", "t")]
    ticks = np.rint(1e4 * time_s).astype(np.int32)
    assert np.allclose(ticks, 1e4 * time_s, atol=1e-8, rtol=0)
    idx, group = np.unique(source, return_inverse=True)
    ids = np.array([lookup[k] for k in idx], np.int32)[group]
    for trial in np.unique(trials):
        yield int(trial), ticks[trials == trial], ids[trials == trial]


def compare(func, nodes, outgoing, name, limit):
    look = {v: i for i, v in enumerate(nodes)}
    clamped = [look[v] for v in SUGAR]
    motor = look[MN9]
    n = len(nodes)
    solver = Solver(func, outgoing, clamped)
    rows = []

    def pack(t, i):
        return np.sort(t.astype(np.int64) * n + i)

    for trial, t, i in episodes(name, look):
        if trial >= limit:
            break
        chosen = np.isin(i, clamped)
        a, b, (edges, updates, due), ms = solver.run(t[chosen], i[chosen])
        expected = pack(t[~chosen], i[~chosen])
        actual = pack(a, b)
        assert np.all(np.diff(expected) > 0) and np.all(np.diff(actual) > 0)
        diff = np.setxor1d(expected, actual, assume_unique=True)
        correct = (len(expected) + len(actual) - len(diff)) // 2
        d = {
            "trial": trial,
            "input_spikes": int(chosen.sum()),
            "reference": len(expected),
            "replay": len(actual),
            "exact": correct,
            "reference_mn9": int((i == motor).sum()),
            "replay_mn9": int((b == motor).sum()),
            "cells_firing": len(np.unique(b)),
            "edge_visits": edges,
            "cell_updates": updates,
            "predictions": due,
            "elapsed_ms": round(ms, 5),
        }
        if diff.size:
            d["first_difference"] = {
                "tick": int(diff[0] // n),
                "id": str(nodes[diff[0] % n]),
                "reference_only": bool(diff[0] in expected),
            }
        rows.append(d)
    sums = {k: sum(r[k] for r in rows) for k in ("input_spikes", "reference", "replay", "exact")}
    sums.update(
        input_hz_per_channel=sums["input_spikes"] / (len(rows) * len(clamped)),
        exact_trials=sum(r["reference"] == r["replay"] == r["exact"] for r in rows),
    )
    for k in ["reference_mn9", "replay_mn9", "cells_firing", "edge_visits", "elapsed_ms"]:
        sums[k + "_mean"] = float(np.mean([r[k] for r in rows]))
        sums[k + "_p10_p50_p90"] = np.percentile([r[k] for r in rows], [10, 50, 90]).tolist()
    print(name, sums, flush=True)
    return {"name": name, "summary": sums, "trials": rows}


def main(args):
    func = build()
    nodes, out = reference_graph("630")
    record = {
        "source": SHIU,
        "version": 630,
        "cells": len(nodes),
        "pairs": out.nnz,
        "example_mn9": str(MN9),
        "tick_ms": 0.1,
        "python": platform.python_version(),
        "compiler": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
        "trials": [compare(func, nodes, out, key, args.trials) for key in ("sugar100", "sugar")],
    }
    newer = np.loadtxt(
        SOURCES["reference"]["cells783"].path(),
        dtype=np.int64,
        delimiter=",",
        skiprows=1,
        usecols=(0,),
    )
    record["stimulus_ids_missing_in_783"] = sorted(map(str, set(SUGAR) - set(newer)))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "spike-replay.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trials", type=int, default=30, choices=range(1, 31))
    cli.add_argument("--output", type=Path, default=RESULTS)
    main(cli.parse_args())
