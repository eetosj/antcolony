"""Closed-loop CPU latency, including local observations and kinematics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from connectome import load
from cpu_bench import build, permute
from inputs import RESULTS
from rates import weights
from trail import READOUT, SENSORS, run


class CpuBrain:
    def __init__(self, dataset, fn):
        counts, info = load(dataset)
        order = np.lexsort(tuple(info[k] for k in ("hemi", "cell", "category", "sc")))
        self.w = permute(weights(counts, info["nt"]), order)
        self.w.check_format(full_check=True)
        self.fn = fn

        def ix(name, side):
            return np.flatnonzero(((info["cell"] == name) & (info["hemi"] == side))[order])

        self.olfactory = [ix(SENSORS, s) for s in "LR"]
        self.outputs = np.concatenate([ix(name, s) for name in READOUT for s in "LR"])
        assert len(self.outputs) == 8 and all(map(len, self.olfactory))

    def begin(self):
        self.x = np.zeros((self.w.shape[0], self.width), np.float32)
        self.tmp = np.zeros_like(self.x)
        self.drive = np.zeros_like(self.x)

    def advance(self, uv):
        n = len(uv)
        if n > self.width:
            raise ValueError("Batch too narrow")
        for side, group in enumerate(self.olfactory):
            self.drive[group, :n] = uv[:, side]
        w = self.w
        if self.fn(*self.x.shape, 6, w.indptr, w.indices, w.data, self.x, self.drive, self.tmp):
            raise ValueError("Invalid width")
        self.x, self.tmp = self.tmp, self.x
        return self.x[self.outputs, :n].T.astype(float)


def profile(dataset, fn, target):
    first = json.loads((RESULTS / (dataset + "-trail.json")).read_text())
    coeff = np.array(first["static"]["calibrated"]["coefs"])
    brain = CpuBrain(dataset, fn)
    report = []
    for active, width in [(8, 8), (32, 32), (50, 50), (50, 64)]:
        brain.width = width
        brain.begin()
        for _ in range(10):
            brain.advance(np.ones((active, 2)) * 0.5)
        latency = []
        r = run(brain, "calibrated", coeff, width=active, latency=latency)
        r.update(
            width=width,
            p50_p90_p95_p99_ms=np.percentile(latency, [50, 90, 95, 99]).round(5).tolist(),
            updates_per_s=len(latency) / r["elapsed_s"],
        )
        if width == 32:
            reference = first["trail"]["calibrated"]
            row = np.array(r["worker_0_xy_every_0.1s"])
            r["max_recorded_trace_delta_vs_gpu_mm"] = float(
                np.abs(row - reference["worker_0_xy_every_0.1s"]).max()
            )
        if width == 64:
            for k in ("advance", "inside", "worker_0_xy_every_0.1s"):
                np.testing.assert_allclose(r[k], report[-1][k], atol=1e-5, rtol=0)
            r["matches_unpadded_saved_observations"] = True
            assert np.count_nonzero(brain.x[:, active:]) == 0
        print(
            dataset,
            active,
            width,
            r["successes"],
            r["elapsed_s"],
            r["p50_p90_p95_p99_ms"],
            flush=True,
        )
        report.append(r)
    (target / (dataset + "-closed-cpu.json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=RESULTS)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    func = build()
    for data in ["male", "fafb"]:
        profile(data, func, args.output)
