"""A/B test storage order on full graphs under the same GPU conditions."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
from benchmark import run_one
from connectome import load
from cpu_bench import permute
from inputs import RESULTS
from rates import reference, stimuli, weights


def measure(dataset, widths, output, blocks):
    import cupy as cp
    from cupyx.scipy.sparse import csr_matrix

    counts, info = load(dataset)
    w = weights(counts, info["nt"])
    del counts
    n = w.shape[0]
    group = np.lexsort(tuple(info[k] for k in ("hemi", "cell", "category", "sc")))
    ordered = permute(w, group)
    canonical = np.arange(n)
    records = []
    # Interleave rather than comparing independent sessions alone.
    for width in widths:
        x, u = stimuli(info, width, np.random.default_rng(20261212 + width))
        target = reference(w, x, u)
        methods = ["row"] if width == 50 else ["row", "fused"]
        for label, order, matrix in [("id", canonical, w), ("type", group, ordered)]:
            if cp.cuda.runtime.memGetInfo()[0] < 1200 * 2**20 + width * n * 12:
                raise RuntimeError("Not enough free device memory with the benchmark headroom")
            g = csr_matrix(matrix)
            for method in methods:
                report = run_one(method, matrix, g, x[order], u[order], target[order], blocks)
                print(
                    dataset,
                    width,
                    label,
                    method,
                    report["median_ms"],
                    report["p90_ms"],
                    report["max_error_vs_reference"],
                    flush=True,
                )
                records.append(dict(layout=label, **report))
            del g
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
        del x, u, target
        (output / (dataset + "-layout.json")).write_text(
            json.dumps(
                {
                    "dataset": dataset,
                    "blocks": blocks,
                    "gpu": cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)[
                        "name"
                    ].decode(),
                    "width_order": widths,
                    "measurements": records,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--widths", type=int, nargs="+", default=[8, 32, 50, 64, 128, 256])
    cli.add_argument("--blocks", type=int, default=15)
    cli.add_argument("--output", type=Path, default=RESULTS)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for ds in ["male", "fafb"]:
        measure(ds, args.widths, args.output, args.blocks)
