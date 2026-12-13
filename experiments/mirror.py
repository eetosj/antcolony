"""FP32 private state with a reduced-precision read mirror, with and without error feedback."""

from __future__ import annotations

import json

import cupy as cp
import numpy as np
from benchmark import time_loop
from closed_gpu import GPU
from connectome import load
from cpu_bench import permute
from inputs import COMPILED, RESULTS
from precision import Pairs
from rates import reference, weights
from trail import STEPS, TRIAL_SEED, run

SOURCE = r"""
#include <cuda_fp16.h>
extern "C" __global__ void mirror(const int* __restrict__ row, const int* __restrict__ col,
       const float* __restrict__ weight,const __half2* __restrict__ x,
       const float2* __restrict__ u,__half2* __restrict__ y,const int n,
       float2* state,float2* error){
    constexpr float scale=16384.f;
    int a=blockIdx.x*blockDim.x+threadIdx.x;
    const int neuron=a/32;
    const int lane=a%32;
    if(neuron>=n)return;
    const int end=row[neuron+1];
    float2 s=make_float2(0,0);
    #pragma unroll 4
    for(int j=row[neuron]; j<end;++j){
        float2 v=__half22float2(x[32*col[j]+lane]);
        float w=weight[j];
        s.x=fmaf(w,v.x,s.x);
        s.y=fmaf(w,v.y,s.y);
    }
    const float2 last=state[a],drive=u[a];
    float2 next=make_float2(0.5f*(last.x+tanhf(0.9f/scale*s.x+drive.x)),
                            0.5f*(last.y+tanhf(0.9f/scale*s.y+drive.y)));
    state[a]=next;
    next.x*=scale;
    next.y*=scale;
    #if FB
    float2 carry=error[a];
    next.x+=carry.x;
    next.y+=carry.y;
    #endif
    __half2 rounded=__float22half2_rn(next);
    y[a]=rounded;
    #if FB
    float2 value=__half22float2(rounded);
    error[a]=make_float2(next.x-value.x,next.y-value.y);
    #endif
}
"""


class Mirrored(GPU):
    def config(self, feedback):
        self.width = 64
        shape = (self.w.shape[0], 64)
        self.x = cp.zeros(shape, cp.float16)
        self.tmp = cp.empty_like(self.x)
        self.drive = cp.zeros(shape, cp.float32)
        self.state = cp.zeros_like(self.drive)
        self.error = cp.zeros_like(self.drive) if feedback else cp.zeros(1, cp.float32)
        kernel = cp.RawKernel("#define FB " + str(int(feedback)) + "\n" + SOURCE, "mirror")
        n = self.w.shape[0]
        buffers = (self.w.indptr, self.w.indices, self.w.data)
        state, error = self.state, self.error

        def step(x, u, tmp):
            kernel(((n + 3) // 4,), (128,), (*buffers, x, u, tmp, np.int32(n), state, error))

        self.fn = step

    def begin(self):
        self.state.fill(0)
        self.error.fill(0)
        super().begin()

    def advance(self, uv):
        samples = cp.asarray(uv, dtype=cp.float32)
        for side, group in enumerate(self.olfactory):
            self.drive[group, : len(uv)] = samples[:, side]
        self.step()
        return cp.asnumpy(self.state[self.outputs, : len(uv)]).T.astype(float)


def evaluate(ds):
    counts, info = load(ds)
    order = np.load(COMPILED / (ds + "-order.npy"), allow_pickle=False)
    m = permute(weights(counts, info["nt"]), order)
    del counts
    coeff = np.array(
        json.loads((RESULTS / (ds + "-trail.json")).read_text())["static"]["calibrated"]["coefs"]
    )
    rng = np.random.default_rng(59184)
    x = rng.uniform(-0.2, 0.2, (len(order), 64)).astype(np.float32)
    u = np.zeros_like(x)
    for side in "LR":
        mask = ((info["cell"] == "ORN_DM1") & (info["hemi"] == side))[order]
        u[mask] = rng.random(64)
    expected = reference(m, x, u)
    rows = []
    refpaths = []
    for mode in ("paired32", "mirror", "feedback"):
        if mode == "paired32":
            brain = Pairs(m, info, order)
            brain.config(False)
            brain.x.set(x)
        else:
            brain = Mirrored(m, info, order)
            brain.config(mode == "feedback")
            brain.state.set(x)
            brain.x.set((16384 * x).astype(np.float16))
        brain.drive.set(u)
        brain.step()
        diff = cp.asnumpy(brain.x if mode == "paired32" else brain.state) - expected
        err = float(np.max(np.abs(diff)))
        assert np.isfinite(err) and err < (2e-5 if mode == "paired32" else 5e-4)
        timing = time_loop(brain.step, cp.cuda.Stream.null.synchronize, 15)
        entry = {"method": mode, "max_one_step_error": err, "isolated": timing, "trials": []}
        for rep in [0, 1, 2, 100, 101, 102]:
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
            if mode == "paired32":
                refpaths.append((paths[0], r))
            original, baseline = refpaths[len(entry["trials"])]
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
        del brain
        cp.get_default_memory_pool().free_all_blocks()
        (RESULTS / (ds + "-mirror.json")).write_text(
            json.dumps(rows, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    for dataset in ["male", "fafb"]:
        evaluate(dataset)
