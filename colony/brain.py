"""Stateful neural populations. No worker has access to another worker's state."""

from __future__ import annotations

import json
import operator
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock

import numpy as np

from .graphs import MODEL, Graph, digest


def native():
    try:
        from . import _native
    except ImportError as exc:
        raise RuntimeError(
            f"Native engine unavailable ({exc}). Run python -m colony build."
        ) from exc
    return _native


def channels(values, n):
    raw = np.asarray(values)
    if raw.ndim != 1 or (raw.size and raw.dtype.kind not in "iu"):
        raise ValueError("Expected one-dimensional integer row indices")
    if np.any(raw < 0) or np.any(raw >= n) or len(np.unique(raw)) != len(raw):
        raise ValueError("Duplicate or invalid channel index")
    result = raw.astype(np.int32, copy=True)
    result.flags.writeable = False
    return result


class _Reference:
    """Independent, unpadded SciPy evaluation used as the numerical oracle."""

    def __init__(self, graph, b, inputs, probes):
        self.w = graph.matrix()
        self.x = np.zeros((graph.n, b), np.float32)
        self.inputs, self.probes = inputs, probes
        self.ticks = 0
        self.info = {"backend": "reference", "device": "SciPy", "width": b, "tiles": 1}

    def step(self, drive, steps):
        if not np.all(np.isfinite(drive)):
            raise ValueError("Non-finite input")
        for _ in range(steps):
            z = self.w @ self.x
            z *= np.float32(0.9)
            z[self.inputs] += drive
            np.tanh(z, out=z)
            self.x += z
            self.x *= np.float32(0.5)
            self.ticks += 1
        return self.x[self.probes]

    def snapshot(self):
        return self.ticks, self.x.copy()

    def restore(self, state, ticks=0):
        if not np.all(np.isfinite(state)):
            raise ValueError("Non-finite state")
        self.x[:] = state
        self.ticks = ticks

    def reset(self):
        self.x.fill(0)
        self.ticks = 0


class Brain:
    """A fixed-size population on one verified graph. Channels use execution rows.

    step() blocks until selected readings are ready. Keep the drive unchanged
    during the call. snapshot() transfers the complete logical state to the CPU.
    """

    def __init__(
        self, graph: Graph, workers: int, inputs=(), probes=(), *, backend="auto", threads=0
    ):
        if not isinstance(graph, Graph):
            raise TypeError("Expected a verified colony.Graph")
        workers = operator.index(workers)
        threads = operator.index(threads)
        if workers < 1 or graph.n * workers > 2**31 - 1 or threads < 0:
            raise ValueError("Invalid population or thread count")
        self.graph = graph
        self.workers = workers
        self.inputs = channels(inputs, graph.n)
        self.probes = channels(probes, graph.n)
        self._lock = RLock()
        if backend == "reference":
            self._engine = _Reference(graph, workers, self.inputs, self.probes)
        else:
            a = graph.arrays
            self._engine = native().Batch(
                a["indptr"],
                a["indices"],
                a["weights"],
                workers,
                self.inputs,
                self.probes,
                backend,
                threads,
            )

    @property
    def ticks(self):
        with self._lock:
            return self._engine.ticks

    @property
    def info(self):
        return dict(self._engine.info)

    def step(self, drive, steps=1):
        """Hold [input,worker] drive fixed. Return final [probe,worker] activity."""
        drive = np.require(drive, dtype=np.float32, requirements=["C", "A"])
        if drive.shape != (len(self.inputs), self.workers):
            raise ValueError("Expected shape (input channels, workers)")
        steps = operator.index(steps)
        with self._lock:
            if not 1 <= steps < 2**31 or self._engine.ticks + steps >= 2**64:
                raise ValueError("Invalid step count or tick overflow")
            return self._engine.step(drive, steps)

    def reset(self):
        with self._lock:
            self._engine.reset()

    def snapshot(self):
        with self._lock:
            return self._engine.snapshot()

    def restore(self, state, ticks=0):
        """Set a finite FP32 [neuron,worker] state, copied into the engine."""
        ticks = operator.index(ticks)
        state = np.require(state, dtype=np.float32, requirements=["C", "A"])
        if state.shape != (self.graph.n, self.workers) or not 0 <= ticks < 2**64:
            raise ValueError("Invalid state shape or tick")
        with self._lock:
            self._engine.restore(state, ticks)

    def _identity(self):
        return dict(
            schema=1,
            graph=self.graph.id,
            model=MODEL,
            workers=self.workers,
            inputs=self.inputs.tolist(),
            probes=self.probes.tolist(),
        )

    def save(self, path):
        """Atomically save neural state and clock, excluding external stimulus generators."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ticks, x = self.snapshot()
        meta = dict(**self._identity(), ticks=ticks, sha256=digest(x), backend=self.info["backend"])
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                np.savez(f, metadata=json.dumps(meta, sort_keys=True), state=x)
                f.flush()
                os.fsync(f.fileno())
                f.close()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)

    def load(self, path):
        """Reject mismatched graph, model, population, I/O order or corrupt data."""
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["metadata"]))
            if any(meta.get(k) != v for k, v in self._identity().items()):
                raise ValueError("Checkpoint does not match this population")
            state = f["state"]
            if state.dtype != np.float32 or digest(state) != meta["sha256"]:
                raise ValueError("Invalid checkpoint state")
            self.restore(state, meta["ticks"])
