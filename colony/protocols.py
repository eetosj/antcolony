"""Named bilateral stimulus, compact activity traces and synchronized timings."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .brain import Brain, native
from .graphs import MODEL, ROOT, digest


def provenance():
    def package(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    def device():
        try:
            return subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    cpu = platform.processor()
    path = Path("/proc/cpuinfo")
    if path.exists():
        cpu = next(
            (
                x.split(":", 1)[1].strip()
                for x in path.read_text().splitlines()
                if x.startswith("model name")
            ),
            cpu,
        )
    files = [
        ROOT / "CMakeLists.txt",
        *sorted((ROOT / "engine").rglob("*")),
        *sorted((ROOT / "colony").glob("*.py")),
        ROOT / "colony" / "releases.json",
        *(
            ROOT / "experiments" / file
            for file in (
                "inputs.py",
                "connectome.py",
                "rates.py",
                "placement.py",
                "spike_replay.py",
                "spike_engine.cpp",
            )
        ),
    ]
    code = hashlib.sha256()
    for path in files:
        if path.is_file() and path.suffix in {".txt", ".cpp", ".cu", ".in", ".hpp", ".py", ".json"}:
            code.update(str(path.relative_to(ROOT)).encode())
            code.update(path.read_bytes())
    meta = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu,
        "gpu": device(),
        "packages": {
            name: package(name)
            for name in ("numpy", "scipy", "pybind11", "nvidia-cuda-runtime", "nvidia-cuda-nvrtc")
        },
        "source_sha256": code.hexdigest(),
        "arguments": sys.argv[1:],
    }
    try:
        lib = native()
    except RuntimeError:
        return meta
    meta.update(compiler=lib.compiler, cuda_build=lib.cuda_enabled)
    with open(lib.__file__, "rb") as f:
        meta["binary_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    return meta


def write_json(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / path.name
        target.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")
        target.replace(path)


class Ports:
    """Probe order is fixed. Keep original IDs as strings for lossless JSON."""

    def __init__(self, graph):
        self.graph = graph
        self.left, self.right = [graph.select("ORN_DM1", s) for s in ("L", "R")]
        groups = [graph.select(cell, s) for cell in ("DM1_lPN", "DNa02") for s in ("L", "R")]
        if not len(self.left) or not len(self.right) or any(len(g) != 1 for g in groups):
            raise ValueError("Incomplete bilateral channels")
        self.inputs = np.concatenate([self.left, self.right])
        self.probes = np.concatenate(groups)

    def metadata(self):
        a = self.graph.arrays

        def describe(i):
            return {
                "id": str(a["ids"][i]),
                "row": int(i),
                "cell": str(a["cell"][i]),
                "side": str(a["hemi"][i]),
            }

        return {
            "inputs": [describe(i) for i in self.inputs],
            "probes": [describe(i) for i in self.probes],
        }

    def expand(self, pair):
        return np.repeat(pair, [len(self.left), len(self.right)], axis=0)


def stimulus(steps, workers, seed):
    """Two side-specific pulses, a quiet interval and a final recovery."""
    rng = np.random.default_rng(seed)
    amplitudes = rng.uniform(0.35, 1.0, size=(2, workers)).astype(np.float32)
    signals = np.zeros((steps, 2, workers), np.float32)
    signals[: max(1, steps // 4), 0] = amplitudes[0]
    signals[steps // 2 : 3 * steps // 4, 1] = amplitudes[1]
    if workers >= 2:
        signals[:, :, -1] = 0
    return signals


def latency(samples):
    ms = np.asarray(samples, dtype=np.float64) * 1e-6
    median, p95, p99 = np.percentile(ms, [50, 95, 99])
    return {
        "median_ms": float(median),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "max_ms": float(ms.max()),
        "wall_s": float(ms.sum() / 1000),
        "updates_per_s": float(1000 / ms.mean()),
    }


def run_trace(graph, backend, threads, workers, steps, seed, folder):
    ports = Ports(graph)
    brain = Brain(graph, workers, ports.inputs, ports.probes, backend=backend, threads=threads)
    u = stimulus(steps, workers, seed)
    activity = np.empty((steps, len(ports.probes), workers), np.float32)
    elapsed = np.empty(steps, np.int64)
    for t, pair in enumerate(u):
        drive = ports.expand(pair)
        start = time.perf_counter_ns()
        activity[t] = brain.step(drive)
        elapsed[t] = time.perf_counter_ns() - start
    if not np.all(np.isfinite(activity)) or (workers >= 2 and np.any(activity[:, :, -1])):
        raise RuntimeError("Invalid trace or leakage into silent worker")
    meta = dict(
        provenance=provenance(),
        graph=graph.manifest,
        ports=ports.metadata(),
        runtime=brain.info,
        steps=steps,
        workers=workers,
        seed=seed,
        latency=latency(elapsed),
        signal_axes=["tick", "L/R", "worker"],
        activity_axes=["tick", "probe", "worker"],
        silent_worker=workers - 1 if workers >= 2 else None,
        hashes={"stimulus": digest(u), "activity": digest(activity), "elapsed_ns": digest(elapsed)},
    )
    folder = Path(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        trace = Path(tmp) / "run"
        trace.mkdir()
        np.savez_compressed(trace / "trace.npz", stimulus=u, activity=activity, elapsed_ns=elapsed)
        write_json(trace / "manifest.json", meta)
        trace.rename(folder)
    print(f"Saved {brain.ticks} ticks on {brain.info['backend']} to {folder}")
    return meta


def benchmark(graph, backend, threads, workers, steps, warmup, seed):
    ports = Ports(graph)
    setup = time.perf_counter()
    brain = Brain(graph, workers, ports.inputs, ports.probes, backend=backend, threads=threads)
    setup = time.perf_counter() - setup
    rng = np.random.default_rng(seed)
    # Rotate through a small bank of distinct stimuli outside the timed allocation path.
    bank = [ports.expand(rng.uniform(0.1, 1.0, (2, workers)).astype(np.float32)) for _ in range(8)]
    for i in range(warmup):
        brain.step(bank[i % len(bank)])
    samples = []
    for i in range(steps):
        drive = bank[i % len(bank)]
        start = time.perf_counter_ns()
        readings = brain.step(drive)
        samples.append(time.perf_counter_ns() - start)
    if not np.isfinite(readings).all() or brain.ticks != warmup + steps:
        raise RuntimeError("Benchmark did not finish cleanly")
    stats = latency(samples)
    return dict(
        graph=graph.key,
        graph_id=graph.id,
        workers=workers,
        runtime=brain.info,
        setup_s=setup,
        steps=steps,
        warmup=warmup,
        seed=seed,
        inputs=len(ports.inputs),
        probes=len(ports.probes),
        **stats,
        worker_updates_per_s=workers * stats["updates_per_s"],
        last_probe_sha256=digest(readings),
        samples_ns=samples,
    )
