"""One deliberately simple signed, bounded rate update for throughput tests.

These are activity deviations about a baseline. No particular time in biological
seconds is implied. This is not a reconstruction of membrane voltages or spikes.
"""

from __future__ import annotations

import numpy as np


def weights(counts, nt, glutamate=-1.0, residual=1.0):
    """Fixed signed weights. Unknown and modulatory effects are hypotheses."""
    sign = np.full(counts.shape[1], residual, np.float32)
    sign[nt == "acetylcholine"] = 1
    sign[(nt == "gaba") | (nt == "histamine")] = -1
    sign[nt == "glutamate"] = glutamate
    total = np.asarray(counts.sum(axis=1, dtype=np.int64)).ravel()
    w = counts.astype(np.float32)
    w.data *= sign[w.indices]
    w.data /= np.repeat(np.maximum(total, 1).astype(np.float32), np.diff(w.indptr))
    return w


def reference(matrix, x, drive):
    y = matrix @ x
    y *= np.float32(0.9)
    y += drive
    np.tanh(y, out=y)
    y += x
    y *= np.float32(0.5)
    return y


def stimuli(info, width, rng):
    n = len(info["cell"])
    x = rng.uniform(-0.2, 0.2, size=(n, width)).astype(np.float32)
    drive = np.zeros_like(x)
    for side in ["L", "R"]:
        sel = (info["cell"] == "ORN_DM1") & (info["hemi"] == side)
        if not sel.any():
            raise ValueError(f"No {side} sensory neurons")
        drive[sel] = rng.uniform(0, 1, size=width)
    return x, drive


# A warp handles one neuron and up to 32 adjacent worker columns.
# For smaller batches split the incoming connections across lane groups.
_SOURCE = r"""
extern "C" __global__ void step(
    const int* __restrict__ row, const int* __restrict__ col,
    const float* __restrict__ weight, const float* __restrict__ x,
    const float* __restrict__ stimulus, float* __restrict__ y, const int n) {
    constexpr int width = WIDTH;
    constexpr int workers = width < 32 ? width : 32;
    constexpr int parts = 32 / workers;
    constexpr int tiles = width / workers;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int neuron = warp / tiles;
    if (neuron >= n) return;
    const int lane = threadIdx.x % 32;
    const int worker = (warp % tiles) * workers + lane % workers;
    const int target = neuron * width + worker;
    float sum = 0.0f;
    const int end = row[neuron + 1];
    for (int j = row[neuron] + lane / workers; j < end; j += parts) {
        sum = fmaf(weight[j], x[col[j] * width + worker], sum);
    }
    #pragma unroll
    for (int offset = 16; offset >= workers; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane < workers)
        y[target] = 0.5f * (x[target] + tanhf(0.9f * sum + stimulus[target]));
}
"""


def fused_step(matrix, width):
    """Return a GPU update for a C-order [neuron, worker] batch."""
    import cupy as cp

    if width not in (1, 2, 4, 8, 16) and (width <= 0 or width % 32):
        raise ValueError("Use widths 1/2/4/8/16 or a positive multiple of 32")
    if matrix.shape[0] * width >= 2**31 or matrix.nnz >= 2**31:
        raise ValueError("32-bit offsets would overflow")
    if (
        matrix.dtype != np.float32
        or matrix.indices.dtype != np.int32
        or matrix.indptr.dtype != np.int32
    ):
        raise ValueError("Fused kernel requires int32 indices, float32 values")
    kernel = cp.RawKernel(_SOURCE.replace("WIDTH", str(width)), "step")
    n = matrix.shape[0]
    warps = n * max(width // 32, 1)
    args = (matrix.indptr, matrix.indices, matrix.data)

    def step(x, stimulus, out):
        kernel(((warps + 3) // 4,), (128,), (*args, x, stimulus, out, np.int32(n)))

    return step
