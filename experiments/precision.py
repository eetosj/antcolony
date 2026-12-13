"""Paired worker lanes with full and scaled half-precision neural storage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cupy as cp
import numpy as np
from benchmark import time_loop
from closed_gpu import GPU
from connectome import load
from cpu_bench import permute
from inputs import COMPILED, RESULTS
from rates import reference, weights
from trail import STEPS, TRIAL_SEED, run

SOURCE = r"""
#include <cuda_fp16.h>
#if MIXED
using pair_t = __half2;
__device__ __forceinline__ float2 unpack(pair_t x){
    return __half22float2(x);
}
__device__ __forceinline__ pair_t pack(float2 x){
    return __float22half2_rn(x);
}
constexpr float k=16384.f;
#else
using pair_t=float2;
__device__ __forceinline__ float2 unpack(pair_t x){return x;}
__device__ __forceinline__ pair_t pack(float2 x){return x;}
constexpr float k=1.f;
#endif
extern "C" __global__ void pairs(const int* __restrict__ row, const int* __restrict__ col,
       const float* __restrict__ weight,const pair_t* __restrict__ x,
       const float2* __restrict__ u,pair_t* __restrict__ y,const int n){
    constexpr int stride=32;
    int a=blockIdx.x*blockDim.x+threadIdx.x;
    const int neuron=a/stride;
    const int lane=a%stride;
    if(neuron>=n)return;
    const int end=row[neuron+1];
    float2 s=make_float2(0,0);
    #pragma unroll 4
    for(int j=row[neuron]; j<end;++j){
        float2 v=unpack(x[stride*col[j]+lane]);
        float w=weight[j];
        s.x=fmaf(w,v.x,s.x);
        s.y=fmaf(w,v.y,s.y);
    }
    float2 last=unpack(x[a]);
    float2 drive=u[a];
    y[a]=pack(make_float2(0.5f*(last.x+k*tanhf(0.9f/k*s.x+drive.x)),
                          0.5f*(last.y+k*tanhf(0.9f/k*s.y+drive.y))));
}
"""


class Pairs(GPU):
    def config(self, mixed):
        self.width = 64
        self.scale = 16384 if mixed else 1
        self.x = cp.zeros((self.w.shape[0], 64), cp.float16 if mixed else cp.float32)
        self.tmp = cp.empty_like(self.x)
        self.drive = cp.zeros(self.x.shape, cp.float32)
        kernel = cp.RawKernel("#define MIXED " + str(int(mixed)) + "\n" + SOURCE, "pairs")
        n = self.w.shape[0]
        buffers = (self.w.indptr, self.w.indices, self.w.data)

        def advance(x, u, tmp):
            kernel(((n + 3) // 4,), (128,), (*buffers, x, u, tmp, np.int32(n)))

        self.fn = advance

    def advance(self, uv):
        return super().advance(uv) / self.scale


def evaluate(ds, out):
    counts, info = load(ds)
    order = np.load(COMPILED / (ds + "-order.npy"), allow_pickle=False)
    m = permute(weights(counts, info["nt"]), order)
    del counts
    brain = Pairs(m, info, order)
    coeff = np.array(
        json.loads((RESULTS / (ds + "-trail.json")).read_text())["static"]["calibrated"]["coefs"]
    )
    rng = np.random.default_rng(59184)
    x = rng.uniform(-0.2, 0.2, (len(order), 64)).astype(np.float32)
    u = np.zeros_like(x)
    for side in brain.olfactory:
        u[cp.asnumpy(side)] = rng.random(64)
    expected = reference(m, x, u)
    rows = []
    refpaths = []
    for mode in ("scalar32", "paired32", "paired16"):
        if mode == "scalar32":
            brain.configure(64, "fused")
            brain.scale = 1
        else:
            brain.config(mode == "paired16")
        brain.x.set((x * brain.scale).astype(brain.x.dtype))
        brain.drive.set(u)
        brain.step()
        diff = cp.asnumpy(brain.x).astype(np.float32) / brain.scale - expected
        err = float(np.max(np.abs(diff)))
        assert np.isfinite(err) and err < (5e-4 if brain.scale > 1 else 2e-5)
        timing = time_loop(brain.step, cp.cuda.Stream.null.synchronize, 15)
        entry = {"method": mode, "max_one_step_error": err, "isolated": timing, "trials": []}
        for rep in range(3):
            latency, paths = [], []
            r = run(
                brain,
                "calibrated",
                coeff,
                width=50,
                latency=latency,
                seed=TRIAL_SEED + rep,
                trace=paths,
            )
            assert not cp.count_nonzero(brain.x[:, 50:]).item()
            if mode == "scalar32":
                refpaths.append((paths[0], r))
            original, baseline = refpaths[rep]
            max_move = float(np.linalg.norm(original - paths[0], axis=2).max())
            report = {
                "seed": TRIAL_SEED + rep,
                "steps": STEPS,
                "successes": r["successes"],
                "elapsed_s": r["elapsed_s"],
                "max_position_error_mm": max_move,
                "max_inside_error": float(
                    np.max(np.abs(np.array(r["inside"]) - baseline["inside"]))
                ),
                "max_advance_error": float(
                    np.max(np.abs(np.array(r["advance"]) - baseline["advance"]))
                ),
                "p50_p95_p99_ms": np.percentile(latency, [50, 95, 99]).round(5).tolist(),
                "short_equivalence": max_move <= 0.1 and r["successes"] == baseline["successes"],
            }
            entry["trials"].append(report)
            print(
                ds,
                mode,
                rep,
                "median",
                timing["median_ms"],
                "run",
                r["elapsed_s"],
                "p95",
                report["p50_p95_p99_ms"][1],
                "max mm",
                round(max_move, 6),
                r["successes"],
                flush=True,
            )
        rows.append(entry)
        brain.clear()
        (out / (ds + "-precision.json")).write_text(
            json.dumps(rows, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=RESULTS)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for ds in ["male", "fafb"]:
        evaluate(ds, args.output)
