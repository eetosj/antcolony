"""Streaming, bounded snapshots and portable replay bundles."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..graphs import ROOT
from ..protocols import latency, provenance, write_json
from .model import ACT, EVENT, FRAME, SCHEMA, file_hash, fingerprint
from .observers import summarize
from .runner import EVENT_NAMES, Experiment

FORM = "colony-world-parquet-v1"


def source():
    folders = [ROOT / "colony" / "world", ROOT / "engine"]
    paths = [ROOT / "CMakeLists.txt", *sorted((ROOT / "colony").glob("*.py"))]
    for folder in folders:
        paths.extend(
            sorted(
                p for p in folder.rglob("*") if p.suffix in {".py", ".hpp", ".cu", ".in", ".cpp"}
            )
        )
    digest = fingerprint({str(p.relative_to(ROOT)): file_hash(p) for p in paths})
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=ROOT, stderr=subprocess.DEVNULL
            )
        )
    except (OSError, subprocess.CalledProcessError):
        rev, dirty = None, None
    return dict(revision=rev, dirty=dirty, source_sha256=digest)


def labels(text, n):
    return pa.repeat(pa.scalar(text, pa.string()), n)


def number_table(values, names, ints):
    d = {}
    for col, name in enumerate(names):
        data = values[:, col]
        if name in ints:
            data = data.astype(np.int64)
        d[name] = data
    return d


def fixed(x, typ):
    return pa.FixedSizeListArray.from_arrays(pa.array(x.reshape(-1), type=typ), x.shape[-1])


def matrix(column):
    flat = column.combine_chunks()
    return flat.values.to_numpy(zero_copy_only=False).reshape(len(flat), flat.type.list_size)


class Writer:
    """Single background writer. At most two complete chunks may be queued."""

    def __init__(self, folder, run, probes, channels):
        self.folder = folder
        self.run = run
        self.probes = probes
        self.channels = channels
        self.handles = {}
        self.event_count = 0
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="colony-log")
        self.tasks = deque()
        self.wait = 0.0

    def table(self, name, d):
        t = pa.table(d)
        if name not in self.handles:
            self.handles[name] = pq.ParquetWriter(
                self.folder / f"{name}.parquet", t.schema, compression="zstd"
            )
        if t.num_rows:
            self.handles[name].write_table(t)

    def write(self, block):
        frames = block.frames.reshape(-1, len(FRAME))
        f = number_table(frames, FRAME, {"tick", "worker", "wall", "collision", "waiting"})
        f["run"] = labels(self.run, len(frames))
        self.table("frames", f)
        if self.probes:
            features = {"input": self.channels, "activity": self.probes, "preclamp": len(ACT)}
            p = {key: f[key] for key in ("run", "tick", "worker")}
            for feature, size in features.items():
                values = block.neural.get(feature, np.empty((0, size))).reshape(-1, size)
                p[feature] = fixed(values, pa.float64() if feature == "preclamp" else pa.float32())
            self.table("probes", p)
        count = len(block.events)
        e = number_table(block.events, EVENT, {"tick", "kind", "worker", "other"})
        e["run"] = labels(self.run, count)
        e["event_id"] = np.arange(self.event_count, self.event_count + count, dtype=np.int64)
        e["type"] = pa.array(EVENT_NAMES).take(pa.array(e["kind"]))
        self.event_count += count
        self.table("events", e)
        if block.fields:
            ids, planes = zip(*block.fields, strict=True)
            self.table(
                "fields",
                dict(
                    run=labels(self.run, len(ids)),
                    tick=pa.array(ids, type=pa.int64()),
                    concentration=pa.array(
                        [plane.astype("<f4", copy=False).tobytes() for plane in planes],
                        type=pa.binary(),
                    ),
                ),
            )

    def submit(self, block):
        if len(self.tasks) >= 2:
            t = time.perf_counter()
            self.tasks.popleft().result()
            self.wait += time.perf_counter() - t
        self.tasks.append(self.pool.submit(self.write, block))

    def close(self):
        try:
            self.pool.shutdown(wait=True)
            for future in self.tasks:
                future.result()
        finally:
            for handle in self.handles.values():
                handle.close()


def files(folder):
    return {
        p.name: file_hash(p)
        for p in sorted(folder.iterdir())
        if p.is_file() and p.name != "manifest.json"
    }


def profile_summary(times, wall, steps, wait):
    result = {
        "wall_s": wall,
        "steps": steps,
        "writer_backpressure_s": wait,
        "steps_per_wall_second": steps / wall,
    }
    if not times:
        return result
    timing = np.concatenate(times)
    total = timing.sum(axis=1)
    result["synchronized_step"] = latency(total)
    result["outside_controller_fraction"] = float(
        (timing[:, 0].sum() + timing[:, 2].sum()) / total.sum()
    )
    for i, stage in enumerate(["sensing", "neural", "world_and_sampling"]):
        if timing[:, i].any():
            result[stage] = latency(timing[:, i])
    return result


def record(
    exp,
    folder,
    *,
    until=None,
    chunk=256,
    profile=True,
    fields=True,
    checkpoint=False,
    checkpoint_tick=None,
    progress=None,
    live=None,
):
    """Run to a fixed boundary. Publish files atomically only after audit."""
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(f"Run directory already exists at {folder}")
    end = exp.steps if until is None else int(until)
    start = exp.ticks
    if not start < end <= exp.steps or not 1 <= chunk <= 10000:
        raise ValueError("Invalid run interval or chunk size")
    if checkpoint_tick is not None and not start < checkpoint_tick < end:
        raise ValueError("Intermediate checkpoint must fall within run")
    folder.parent.mkdir(parents=True, exist_ok=True)
    metadata = exp.metadata()
    ident = fingerprint(
        dict(scenario=exp.id, first=start, last=end, engine=metadata.get("controller_id"))
    )[:24]
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        path = Path(tmp) / "run"
        path.mkdir()
        write_json(path / "scenario.json", exp.spec)
        if start:
            exp.save(path / "start.npz")
        initial = exp.world.state().tolist()
        balance = exp.world.ledger()
        w = exp.world
        observations = metadata.get("ports", {}).get("probes", [])
        if observations:
            pq.write_table(
                pa.Table.from_pylist([dict(column=i, **q) for i, q in enumerate(observations)]),
                path / "neurons.parquet",
                compression="zstd",
            )
        manifest = dict(
            format=FORM,
            schema=SCHEMA,
            run=ident,
            scenario_sha256=exp.id,
            start=start,
            stop=end,
            initial=initial,
            initial_ledger=balance,
            engine=metadata,
            provenance=provenance(),
            source=source(),
            field_shape=list(w.field().shape),
            field_dtype="little-endian float32 concentration",
            seed=w.physics["seed"],
            dt=w.dt,
            sampling="Rows have post-step poses and actuators/sensory values from the preceding decision.",
            fields_enabled=fields,
            events=list(EVENT_NAMES),
        )
        if live is not None:
            live.begin(manifest, exp.spec)
        writer = Writer(
            path, ident, len(observations), len(metadata.get("ports", {}).get("channels", []))
        )
        timings = []
        t0 = time.perf_counter()
        try:
            while exp.ticks < end:
                stop = min(end, exp.ticks + chunk)
                if checkpoint_tick is not None and exp.ticks < checkpoint_tick < stop:
                    stop = checkpoint_tick
                if live is None:
                    block = exp.advance(stop - exp.ticks, profile=profile, fields=fields)
                else:
                    block = live.advance(exp, stop, profile=profile, fields=fields)
                writer.submit(block)
                if profile:
                    timings.append(block.timing)
                if exp.ticks == checkpoint_tick:
                    exp.save(path / "middle.npz")
                if progress:
                    progress(exp.ticks, time.perf_counter() - t0)
        finally:
            writer.close()
        elapsed = time.perf_counter() - t0
        manifest["performance"] = profile_summary(timings, elapsed, end - start, writer.wait)
        manifest["performance"]["wall_rate"] = (end - start) * w.dt / elapsed
        manifest["performance"]["includes_final_serialization"] = False
        if live is not None:
            manifest["performance"]["live"] = live.stats()
        if profile:
            np.save(path / "timing_ns.npy", np.concatenate(timings), allow_pickle=False)
        if checkpoint:
            exp.save(path / "end.npz")
        manifest.update(
            final=w.state().tolist(),
            ledger=w.ledger(),
            event_count=writer.event_count,
            checkpoint_tick=checkpoint_tick,
        )
        # Observers run only after the final world has been committed.
        write_json(path / "summary.json", summarize(path, manifest, exp.spec))
        manifest["sha256"] = files(path)
        write_json(path / "manifest.json", manifest)
        path.rename(folder)
    return manifest


def inspect(folder):
    folder = Path(folder)
    m = json.loads((folder / "manifest.json").read_text())
    if m["format"] != FORM or m["schema"] != SCHEMA:
        raise ValueError("Unknown archive format")
    required = {"scenario.json", "summary.json", "frames.parquet", "events.parquet"}
    if m["engine"]["kind"] == "neural":
        required.update(("probes.parquet", "neurons.parquet"))
        if fingerprint(m["engine"]["ports"]) != m["engine"]["calibration"]["ports_sha256"]:
            raise ValueError("Recorded neuron registry mismatch")
    if m["start"]:
        required.add("start.npz")
    if m["checkpoint_tick"] is not None:
        required.add("middle.npz")
    if not required.issubset(m["sha256"]):
        raise ValueError("Missing required archive entries")
    for name, value in m["sha256"].items():
        if (
            Path(name).name != name
            or not (folder / name).is_file()
            or file_hash(folder / name) != value
        ):
            raise ValueError(f"Archive hash mismatch for {name}")
    spec = json.loads((folder / "scenario.json").read_text())
    if fingerprint(spec) != m["scenario_sha256"]:
        raise ValueError("Scenario digest mismatch")
    identity = dict(
        scenario=m["scenario_sha256"],
        first=m["start"],
        last=m["stop"],
        engine=m["engine"].get("controller_id"),
    )
    if (
        fingerprint(identity)[:24] != m["run"]
        or not 0 <= m["start"] < m["stop"] <= spec["steps"]
        or m["dt"] != spec["world"]["physics"]["dt"]
        or m["seed"] != spec["world"]["physics"]["seed"]
        or m["engine"]["kind"] != spec["controller"]["kind"]
        or m["engine"]["world_id"] != fingerprint(spec["world"])
    ):
        raise ValueError("Inconsistent run identity or recorded clock")
    return m, spec


def verify(folder):
    """Replay all decisions from the recorded start with the same backend."""
    path = Path(folder)
    m, spec = inspect(path)
    backend = m["engine"]["backend"]
    exp = Experiment(spec, backend=backend)
    if exp.metadata().get("controller_id") != m["engine"].get("controller_id"):
        raise ValueError("Replay requires the recorded graph, motor calibration and backend")
    if m["start"]:
        exp.load(path / "start.npz")
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "recomputed"
        trial = record(exp, target, until=m["stop"], profile=False, fields=m["fields_enabled"])
        for key in (
            "run",
            "initial",
            "initial_ledger",
            "ledger",
            "final",
            "event_count",
            "field_shape",
        ):
            if trial[key] != m[key]:
                raise ValueError(f"Replay diverged at {key}")
        for filename in ("frames", "events", "probes", "neurons", "fields"):
            file = filename + ".parquet"
            if (file in m["sha256"]) != (file in trial["sha256"]):
                raise ValueError(f"Replay table set changed for {filename}")
            if file in m["sha256"]:
                left = pq.ParquetFile(path / file)
                right = pq.ParquetFile(target / file)
                if (
                    left.schema_arrow != right.schema_arrow
                    or left.metadata.num_rows != right.metadata.num_rows
                ):
                    raise ValueError(f"{filename} schema or row count changed")
                for a, b in zip(left.iter_batches(), right.iter_batches(), strict=True):
                    if not a.equals(b):
                        raise ValueError(f"{filename} replay diverged")
        if file_hash(path / "summary.json") != file_hash(target / "summary.json"):
            raise ValueError("Observer summaries diverged")
    return trial["run"]
