"""Time actual recurrent graph updates, with isolated state per worker."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
from connectome import load
from inputs import RESULTS
from rates import fused_step, reference, stimuli, weights


def time_loop(advance, sync, blocks):
    def elapsed(repeats):
        sync()
        start = time.perf_counter_ns()
        for _ in range(repeats):
            advance()
        sync()
        return (time.perf_counter_ns() - start) / (repeats * 1.0e6)

    elapsed(3)
    steps = max(1, min(200, int(40 / max(0.01, elapsed(2)))))
    samples = [elapsed(steps) for _ in range(blocks)]
    return {
        "steps_per_block": steps,
        "median_ms": round(float(np.median(samples)), 5),
        "p10_ms": round(float(np.percentile(samples, 10)), 5),
        "p90_ms": round(float(np.percentile(samples, 90)), 5),
        "samples_ms": [round(x, 5) for x in samples],
    }


def row_spmm(w, x, tmp):
    """Expose row-major cuSPARSE CSR_ALG2 for a controlled comparison.

    CuPy's high-level spmm currently uses column-major dense descriptors.
    This optional benchmark adapter uses private bindings for the pinned version.
    """
    import cupy as cp
    from cupy_backends.cuda.libs import cusparse as cs
    from cupyx.cusparse import DnMatDescriptor, SpMatDescriptor

    a = SpMatDescriptor.create(w)
    data_type = 0  # CUDA_R_32F
    algorithm = 6  # CUSPARSE_SPMM_CSR_ALG2 in cusparse.h

    def descriptor(v):
        assert v.dtype == np.float32 and v.flags.c_contiguous
        ptr = cs.createDnMat(*v.shape, v.shape[1], v.data.ptr, data_type, cs.CUSPARSE_ORDER_ROW)
        return DnMatDescriptor(ptr, cs.dnMatGet, cs.destroyDnMat)

    dense = {id(v): descriptor(v) for v in (x, tmp)}
    alpha, beta = np.float32(1), np.float32(0)
    scalars = np.array([alpha, beta], dtype=np.float32)
    op = cs.CUSPARSE_OPERATION_NON_TRANSPOSE
    handle = cp.cuda.device.get_cusparse_handle()

    def parameters(v, out):
        return (
            handle,
            op,
            op,
            scalars.ctypes.data,
            a.desc,
            dense[id(v)].desc,
            scalars.ctypes.data + scalars.itemsize,
            dense[id(out)].desc,
            data_type,
            algorithm,
        )

    workspace = cp.empty(max(1, cs.spMM_bufferSize(*parameters(x, tmp))), cp.uint8)

    def multiply(v, out):
        cs.spMM(*parameters(v, out), workspace.data.ptr)

    return multiply


def run_one(method, w, gpu_w, host_x, host_u, check, blocks):
    cp = None
    if method == "scipy":
        x, u = host_x, host_u

        def sync():
            pass

        def advance():
            nonlocal x
            x = reference(w, x, u)
    else:
        import cupy as cp

        order = "C" if method != "cusparse" else "F"
        x, u = cp.array(host_x, order=order), cp.array(host_u, order=order)
        tmp = cp.empty_like(x, order=order)
        sync = cp.cuda.Stream.null.synchronize
        if method in ("cusparse", "row"):
            mul = row_spmm(gpu_w, x, tmp) if method == "row" else None
            from cupyx import cusparse

            mix = cp.ElementwiseKernel(
                "float32 x, float32 y, float32 u", "float32 z", "z=0.5f*(x+tanhf(0.9f*y+u))", "mix"
            )

            def advance():
                nonlocal x, tmp
                if mul is not None:
                    mul(x, tmp)
                elif x.shape[1] == 1:
                    cusparse.spmv(gpu_w, x[:, 0], y=tmp[:, 0])
                else:
                    cusparse.spmm(gpu_w, x, c=tmp)
                mix(x, tmp, u, tmp)
                x, tmp = tmp, x
        elif method == "fused":
            step = fused_step(gpu_w, x.shape[1])

            def advance():
                nonlocal x, tmp
                step(x, u, tmp)
                x, tmp = tmp, x
        else:
            raise ValueError(method)
    advance()
    candidate = x if cp is None else cp.asnumpy(x)
    error = float(np.max(np.abs(candidate - check)))
    if not np.isfinite(error) or error > 2e-5:
        raise AssertionError(f"{method} failed SciPy equivalence, max |error| = {error}")
    del candidate
    out = time_loop(advance, sync, blocks)
    out.update(
        method=method,
        width=x.shape[1],
        max_error_vs_reference=error,
        worker_updates_per_s=round(1000 * x.shape[1] / out["median_ms"], 1),
    )
    if cp:
        out["live_cupy_mib"] = round(cp.get_default_memory_pool().used_bytes() / 2**20, 2)
    return out


def measure(dataset, threshold, args):
    methods = args.methods
    use_gpu = any(m != "scipy" for m in methods)
    counts, info = load(dataset, threshold)
    w = weights(counts, info["nt"])
    del counts
    packages = ["numpy", "scipy", "duckdb", "pyarrow"]
    gpu_w = None
    hw = {
        "system": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
    }
    if Path("/proc/cpuinfo").exists():
        hw["cpu"] = next(
            (
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            None,
        )
    if use_gpu:
        import cupy as cp
        from cupyx.scipy.sparse import csr_matrix

        gpu_w = csr_matrix(w)
        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        hw.update(
            gpu=props["name"].decode(),
            gpu_memory_bytes=props["totalGlobalMem"],
            cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
            cuda_driver=cp.cuda.runtime.driverGetVersion(),
        )
        packages += ["cupy-cuda13x", "nvidia-cusparse", "nvidia-cuda-nvrtc"]
    meta = {
        "dataset": dataset,
        "min_synapses": threshold,
        "nodes": w.shape[0],
        "pairs": w.nnz,
        "matrix_bytes": w.data.nbytes + w.indices.nbytes + w.indptr.nbytes,
        "hardware": hw,
        "blocks": args.blocks,
        "seed": 20261212,
        "versions": {},
        "measurements": [],
    }
    for name in packages:
        try:
            meta["versions"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    for width in args.widths:
        x, u = stimuli(info, width, np.random.default_rng(meta["seed"] + width))
        check = reference(w, x, u)
        for method in methods:
            gc.collect()
            if use_gpu:
                cp.get_default_memory_pool().free_all_blocks()
            row = run_one(method, w, gpu_w, x, u, check, args.blocks)
            meta["measurements"].append(row)
            print(
                dataset,
                threshold,
                width,
                method,
                row["median_ms"],
                "ms",
                row["worker_updates_per_s"],
                "worker updates/s",
                flush=True,
            )
        del x, u, check
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"{dataset}-bench-{threshold}.json").write_text(
        json.dumps(meta, indent=2) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--datasets", nargs="+", choices=["male", "fafb"], default=["male", "fafb"])
    cli.add_argument(
        "--methods",
        nargs="+",
        choices=["scipy", "fused", "cusparse", "row"],
        default=["scipy", "cusparse", "row", "fused"],
    )
    cli.add_argument("--widths", nargs="+", type=int, default=[1, 8, 32, 64, 128])
    cli.add_argument("--thresholds", nargs="+", type=int, default=[1, 5])
    cli.add_argument("--blocks", type=int, default=9)
    cli.add_argument("--output", type=Path, default=RESULTS)
    args = cli.parse_args()
    for data in args.datasets:
        for cutoff in args.thresholds:
            measure(data, cutoff, args)
