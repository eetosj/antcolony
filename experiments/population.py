"""One thousand independent local movement loops at two full-precision layouts."""

from __future__ import annotations

import gc
import json
import time

import cupy as cp
import numpy as np
from closed_gpu import GPU
from connectome import load
from cpu_bench import permute
from inputs import COMPILED, RESULTS
from precision import Pairs
from rates import weights
from trail import DT, SPEED, TRIAL_SEED, ridge

ACTIVE = 1000
PADDED = 1024
STEPS = 120


class Tiled(Pairs):
    def configure(self, width, method):
        assert width == PADDED
        if cp.cuda.runtime.memGetInfo()[0] < 12 * self.w.shape[0] * width + 1200 * 2**20:
            raise RuntimeError("Insufficient device headroom for the population trial")
        self.config(False)
        shape = (16, self.w.shape[0], 64)
        self.x = cp.empty(shape, cp.float32)
        self.tmp = cp.empty_like(self.x)
        self.drive = cp.empty_like(self.x)
        self.begin()

    def advance(self, uv):
        samples = cp.zeros((PADDED, 2), dtype=cp.float32)
        samples[:ACTIVE].set(uv.astype(np.float32))
        for s, indices in enumerate(self.olfactory):
            self.drive[:, indices, :] = samples[:, s].reshape(16, 1, 64)
        for k in range(16):
            self.fn(self.x[k], self.drive[k], self.tmp[k])
        self.x, self.tmp = self.tmp, self.x
        y = self.x[:, self.outputs, :].transpose(0, 2, 1).reshape(PADDED, -1)
        return cp.asnumpy(y[:ACTIVE]).astype(float)


def trial(brain, coeff):
    rng = np.random.default_rng(TRIAL_SEED)
    x = rng.uniform(0, 100, ACTIVE)
    y = ridge(x) + rng.uniform(-3, 3, ACTIVE)
    theta = rng.uniform(-0.2, 0.2, ACTIVE)
    noise = rng.normal(0, 0.06 * np.sqrt(DT), (STEPS, ACTIVE))
    offsets = np.array([1.3, -1.3])
    paths = np.empty((STEPS, ACTIVE, 2))
    for _ in range(4):
        brain.advance(np.ones((ACTIVE, 2)))
    brain.begin()
    latency = []
    start = time.perf_counter()
    for t in range(STEPS):
        before = time.perf_counter_ns()
        c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
        sx = x[:, None] + 4.5 * c - offsets * s
        sy = y[:, None] + 4.5 * s + offsets * c
        uv = np.exp(-0.5 * ((sy - ridge(sx)) / 4) ** 2)
        motor = brain.advance(uv) @ coeff
        theta = theta + DT * np.clip(14 * motor, -4, 4) + noise[t]
        x = x + SPEED * DT * np.cos(theta)
        y = y + SPEED * DT * np.sin(theta)
        paths[t, :, 0] = x
        paths[t, :, 1] = y
        latency.append((time.perf_counter_ns() - before) / 1e6)
    elapsed = time.perf_counter() - start
    assert np.isfinite(paths).all()
    assert not cp.count_nonzero(
        brain.x.reshape(-1, brain.x.shape[-1])[:, -24:]
        if brain.x.ndim == 2
        else brain.x[-1, :, -24:]
    ).item()
    return paths, {
        "steps": STEPS,
        "workers": ACTIVE,
        "columns": PADDED,
        "elapsed_s": elapsed,
        "p50_p95_p99_ms": np.percentile(latency, [50, 95, 99]).tolist(),
        "simulated_s": STEPS * DT,
        "latency_ms": latency,
    }


def evaluate(ds):
    counts, info = load(ds)
    order = np.load(COMPILED / (ds + "-order.npy"), allow_pickle=False)
    m = permute(weights(counts, info["nt"]), order)
    del counts
    coeff = np.array(
        json.loads((RESULTS / (ds + "-trail.json")).read_text())["static"]["calibrated"]["coefs"]
    )
    records = []
    for cls in (GPU, Tiled):
        brain = cls(m, info, order)
        brain.configure(PADDED, "row")
        paths, r = trial(brain, coeff)
        if cls is GPU:
            ref = paths
        r.update(
            method="row" if cls is GPU else "16x64 paired",
            max_delta_mm=float(np.linalg.norm(paths - ref, axis=2).max()),
        )
        print(ds, r["method"], r["elapsed_s"], r["p50_p95_p99_ms"], r["max_delta_mm"], flush=True)
        records.append(r)
        brain.clear()
        del brain
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
    (RESULTS / (ds + "-population.json")).write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    for dataset in ("male", "fafb"):
        evaluate(dataset)
