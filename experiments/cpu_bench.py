"""Second round of rate tests on full graphs, including layout alternatives."""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from benchmark import time_loop
from connectome import load
from inputs import RESULTS
from rates import reference, stimuli, weights
from scipy import sparse
from scipy.sparse.csgraph import breadth_first_order

FLAGS = [
    "-O3",
    "-march=native",
    "-ffp-contract=off",
    "-fno-math-errno",
    "-fopenmp",
    "-std=c++17",
    "-shared",
    "-fPIC",
]


def build():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "rate.so"
        subprocess.run(
            ["g++", *FLAGS, str(Path(__file__).with_name("rate_cpu.cpp")), "-o", str(path)],
            check=True,
        )
        fn = ct.CDLL(str(path)).rate

    def typ(dtype, dim=1):
        return np.ctypeslib.ndpointer(dtype=dtype, ndim=dim, flags="C_CONTIGUOUS")

    fn.argtypes = (
        [ct.c_int] * 3 + [typ(np.int32)] * 2 + [typ(np.float32)] + [typ(np.float32, 2)] * 3
    )
    fn.restype = ct.c_int
    return fn


def reachable(w, drivers):
    out = w.T.tocsr()
    graph = sparse.vstack([out, sparse.csr_matrix(drivers[None, :])], format="csr")
    n = len(drivers)
    graph.resize((n + 1, n + 1))
    found = breadth_first_order(graph, n, return_predecessors=False)[1:]
    return {"cells_reached": len(found), "pairs_reached": int(np.diff(out.indptr)[found].sum())}


def permute(w, order):
    if not np.array_equal(np.sort(order), np.arange(w.shape[0])):
        raise ValueError("Not a permutation")
    result = w[order, :]
    # Preserve within-row summation order for bitwise layout comparisons.
    inverse = np.empty(len(order), np.int32)
    inverse[order] = np.arange(len(order))
    result.indices[:] = inverse[result.indices]
    result.has_sorted_indices = False
    result.has_canonical_format = False
    return result


def test_speed(fn, w, order, x, u, target, threads, blocks):
    data = x[order].copy()
    stim = u[order].copy()
    tmp = np.empty_like(data)
    if (
        w.shape[0] != w.shape[1]
        or data.shape[0] != w.shape[0]
        or data.shape != stim.shape
        or data.size >= 2**31
    ):
        raise ValueError("Invalid rate dimensions")

    def advance():
        nonlocal data, tmp
        if fn(*data.shape, threads, w.indptr, w.indices, w.data, data, stim, tmp):
            raise ValueError("Unsupported batch size")
        data, tmp = tmp, data

    advance()
    err = float(np.max(np.abs(target[order] - data)))
    if not np.isfinite(err) or err > 2e-5:
        raise AssertionError("Numerical parity failed")
    result = time_loop(advance, lambda: None, blocks)
    result.update(width=x.shape[1], threads=threads, error=err)
    return result


def bench(fn, name, output):
    counts, info = load(name)
    w = weights(counts, info["nt"])
    del counts
    w.check_format(full_check=True)
    stats = {
        "dataset": name,
        "compiler": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
        "flags": FLAGS,
        "spontaneous_activity": False,
        "dm1_reachable": reachable(w, info["cell"] == "ORN_DM1"),
        "measurements": [],
    }
    n = w.shape[0]
    group = np.lexsort(tuple(info[k] for k in ("hemi", "cell", "category", "sc")))
    ordered = permute(w, group)
    for width in [1, 8, 32, 64]:
        x, u = stimuli(info, width, np.random.default_rng(20261212 + width))
        target = reference(w, x, u)
        for label, order, matrix in [("id", np.arange(n), w), ("type", group, ordered)]:
            for threads in [1, 6] if label == "id" else [6]:
                r = test_speed(fn, matrix, order, x, u, target, threads, 9)
                stats["measurements"].append(dict(layout=label, **r))
                print(
                    name, width, label, threads, r["median_ms"], r["p90_ms"], r["error"], flush=True
                )
    (output / (name + "-cpu.json")).write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=RESULTS)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    step = build()
    for name in ["male", "fafb"]:
        bench(step, name, args.output)
