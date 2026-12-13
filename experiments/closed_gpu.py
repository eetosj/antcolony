"""Paired CUDA placement study, closed-loop trajectories and larger batches."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import cupy as cp
import numpy as np
from benchmark import row_spmm, time_loop
from connectome import load
from cpu_bench import permute
from cupyx.scipy.sparse import csr_matrix
from inputs import COMPILED, RESULTS
from rates import fused_step, reference, weights
from trail import READOUT, SENSORS, run


class GPU:
    def __init__(self, w, info, order):
        self.w = csr_matrix(w)

        def ix(name, side):
            return np.flatnonzero(((info["cell"] == name) & (info["hemi"] == side))[order])

        self.olfactory = [cp.asarray(ix(SENSORS, s)) for s in "LR"]
        self.outputs = cp.asarray(np.concatenate([ix(name, s) for name in READOUT for s in "LR"]))
        assert self.outputs.size == 8 and all(map(len, self.olfactory))

    def configure(self, width, method):
        self.width = width
        shape = (self.w.shape[0], width)
        if cp.cuda.runtime.memGetInfo()[0] < 12 * shape[0] * width + 1200 * 2**20:
            raise RuntimeError("Insufficient memory headroom")
        self.x = cp.empty(shape, cp.float32)
        self.tmp = cp.empty_like(self.x)
        self.drive = cp.empty_like(self.x)
        if method == "row":
            multiply = row_spmm(self.w, self.x, self.tmp)
            mix = cp.ElementwiseKernel(
                "float32 x, float32 y, float32 u", "float32 z", "z=0.5f*(x+tanhf(0.9f*y+u))", "mix"
            )

            def update(x, u, tmp):
                multiply(x, tmp)
                mix(x, tmp, u, tmp)

            self.fn = update
        else:
            self.fn = fused_step(self.w, width)
        self.begin()

    def begin(self):
        self.x.fill(0)
        self.drive.fill(0)
        cp.cuda.Stream.null.synchronize()

    def step(self):
        self.fn(self.x, self.drive, self.tmp)
        self.x, self.tmp = self.tmp, self.x

    def advance(self, uv):
        samples = cp.asarray(uv, dtype=cp.float32)
        for side, group in enumerate(self.olfactory):
            self.drive[group, : len(uv)] = samples[:, side]
        self.step()
        return cp.asnumpy(self.x[self.outputs, : len(uv)]).T.astype(float)

    def clear(self):
        del self.fn, self.x, self.tmp, self.drive
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()


def test(ds, out):
    counts, info = load(ds)
    w = weights(counts, info["nt"])
    del counts
    coeff = np.array(
        json.loads((RESULTS / (ds + "-trail.json")).read_text())["static"]["calibrated"]["coefs"]
    )
    baseline = json.loads((RESULTS / (ds + "-closed-cpu.json")).read_text())
    group = np.lexsort(tuple(info[k] for k in ("hemi", "cell", "category", "sc")))
    layout = np.load(COMPILED / (ds + "-order.npy"), allow_pickle=False)
    report = []
    for label, order in [("type", group), ("parts", layout)]:
        matrix = permute(w, order)
        brain = GPU(matrix, info, order)
        for b, method, live in [
            (8, "fused", 8),
            (32, "fused", 32),
            (64, "fused", 50),
            (128, "fused", 0),
            (1024, "row", 0),
        ]:
            brain.configure(b, method)
            rng = np.random.default_rng(9075 + b)
            # Draw independent data by row blocks, check 8 columns against SciPy.
            sel = np.linspace(0, b - 1, 8, dtype=int)
            for i in range(0, len(order), 4096):
                a = brain.x[i : i + 4096]
                a.set(rng.uniform(-0.2, 0.2, size=a.shape).astype(np.float32))
            drive = rng.uniform(0, 1, size=(2, b)).astype(np.float32)
            for side, group_ix in enumerate(brain.olfactory):
                brain.drive[group_ix, :] = cp.asarray(drive[side])
            target = reference(matrix, cp.asnumpy(brain.x[:, sel]), cp.asnumpy(brain.drive[:, sel]))
            brain.step()
            error = float(np.max(np.abs(cp.asnumpy(brain.x[:, sel]) - target)))
            if not np.isfinite(error) or error > 2e-5:
                raise AssertionError("Numerical mismatch")
            stats = time_loop(brain.step, cp.cuda.Stream.null.synchronize, 15 if b < 1024 else 9)
            entry = dict(
                layout=label,
                width=b,
                method=method,
                neurons=len(order),
                sampled_max_error=error,
                **stats,
            )
            if live:
                latency = []
                r = run(brain, "calibrated", coeff, width=live, latency=latency)
                ref = next(x for x in baseline if x["n"] == live)
                drift = float(
                    np.abs(
                        np.array(r["worker_0_xy_every_0.1s"]) - ref["worker_0_xy_every_0.1s"]
                    ).max()
                )
                if live < b:
                    assert not cp.count_nonzero(brain.x[:, live:]).item()
                entry.update(
                    workers=live,
                    successes=r["successes"],
                    elapsed_s=r["elapsed_s"],
                    p50_p90_p95_p99_ms=np.percentile(latency, [50, 90, 95, 99]).round(5).tolist(),
                    max_recorded_delta_vs_cpu_mm=drift,
                    median_abs_error_mm=r["median_of_mean_abs_error_mm"],
                )
            print(
                ds,
                label,
                b,
                method,
                stats["median_ms"],
                entry.get("elapsed_s"),
                entry.get("p50_p90_p95_p99_ms"),
                flush=True,
            )
            report.append(entry)
            (out / (ds + "-closed-gpu.json")).write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
            brain.clear()
        del brain, matrix
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=RESULTS)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for ds in ["male", "fafb"]:
        test(ds, args.output)
