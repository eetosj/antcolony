"""Full-graph gates for import integrity, numerical accuracy and worker isolation."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .brain import Brain
from .graphs import ROOT, Graph, prepare
from .protocols import Ports, provenance, write_json

TOLERANCE = 2e-5


def compare(actual, expected, label, exact=False):
    if actual.shape != expected.shape:
        raise AssertionError(f"{label} shape mismatch")
    err = float(np.max(np.abs(actual - expected)))
    if not np.isfinite(err) or err > (0 if exact else TOLERANCE):
        raise AssertionError(f"{label} maximum error {err}")
    return err


def validate_case(graph, width, backends, threads, seed):
    ports = Ports(graph)
    rng = np.random.default_rng(seed)
    x = rng.random((graph.n, width), dtype=np.float32) * 0.4 - 0.2
    inputs = rng.uniform(-0.2, 0.8, (2, len(ports.inputs), width)).astype(np.float32)
    silent = width - 2 if width == 65 else width - 1
    if width > 1:
        x[:, silent] = 0
        inputs[:, :, silent] = 0
    if width >= 3:
        # Put the duplicate across a tile boundary for the 65+ case.
        copy = width - 2 if width != 65 else 64
        x[:, copy] = x[:, 0]
        inputs[:, :, copy] = inputs[:, :, 0]
    order = rng.permutation(width)

    def create(backend):
        return Brain(graph, width, ports.inputs, ports.probes, backend=backend, threads=threads)

    ref = create("reference")
    ref.restore(x)
    ref.step(inputs[0])
    _, first = ref.snapshot()
    ref.step(inputs[0], 2)
    ref.step(inputs[1], 3)
    _, expected = ref.snapshot()
    del ref
    checks = []
    for backend in backends:
        engine = create(backend)
        engine.restore(x)
        readings = engine.step(inputs[0])
        ticks, state = engine.snapshot()
        one = compare(state, first, "single step")
        compare(readings, state[ports.probes], "probe order", exact=True)
        if ticks != 1:
            raise AssertionError("Clock mismatch")
        engine.step(inputs[0], 2)
        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "checkpoint.npz"
            engine.save(checkpoint)
            engine.step(inputs[1], 3)
            _, final = engine.snapshot()
            drift = compare(final, expected, "six-step recurrence")
            if width > 1 and np.any(final[:, silent]):
                raise AssertionError("Silent worker was affected")
            if width >= 3:
                compare(final[:, 0], final[:, copy], "duplicated worker", exact=True)
            engine.reset()
            if engine.ticks or np.any(engine.snapshot()[1]):
                raise AssertionError("Incomplete reset")
            engine.load(checkpoint)
            for _ in range(3):
                engine.step(inputs[1])
            tick, replayed = engine.snapshot()
            if tick != 6:
                raise AssertionError("Restored clock mismatch")
            compare(replayed, final, "checkpoint replay", exact=True)
        engine.restore(x[:, order])
        for drive in inputs:
            engine.step(drive[:, order], 3)
        compare(engine.snapshot()[1], final[:, order], "worker permutation", exact=True)
        checks.append(
            {
                "backend": backend,
                "single_step_max_abs": one,
                "six_step_max_abs": drift,
                "snapshot_resume_exact": True,
                "permutation_exact": True,
                "duplicate_exact": True if width >= 3 else None,
                "silent_zero": True if width > 1 else None,
            }
        )
        del engine
    return dict(graph=graph.key, workers=width, backends=checks)


def long_run(graph, backends, threads, seed, steps=128):
    ports = Ports(graph)
    rng = np.random.default_rng(seed)
    width = 8
    reference = Brain(graph, width, ports.inputs, ports.probes, backend="reference")
    engines = [
        Brain(graph, width, ports.inputs, ports.probes, backend=k, threads=threads)
        for k in backends
    ]
    errors = {k: 0.0 for k in backends}
    for t in range(steps):
        drive = ports.expand(rng.uniform(-0.5, 1.0, (2, width)).astype(np.float32))
        reference.step(drive)
        for engine in engines:
            engine.step(drive)
        if (t + 1) % 16 == 0:
            _, state = reference.snapshot()
            for backend, engine in zip(backends, engines, strict=True):
                err = compare(engine.snapshot()[1], state, "drift")
                errors[backend] = max(errors[backend], err)
    return dict(graph=graph.key, workers=width, steps=steps, sample_every=16, max_abs=errors)


def archived_replay():
    with TemporaryDirectory() as tmp:
        subprocess.run(
            [sys.executable, str(ROOT / "experiments/spike_replay.py"), "--output", tmp],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        results = json.loads((Path(tmp) / "spike-replay.json").read_text())
    summary = [x["summary"] for x in results["trials"]]
    report = {
        "version": results["version"],
        "source": results["source"],
        "exact_trials": sum(x["exact_trials"] for x in summary),
        "exact_downstream": sum(x["exact"] for x in summary),
    }
    if report["exact_trials"] != 60 or report["exact_downstream"] != 614325:
        raise AssertionError("Archived spiking replay changed")
    return report


def validate(args):
    record = {
        "provenance": provenance(),
        "seed": args.seed,
        "tolerance": TOLERANCE,
        "clean_import": args.rebuild,
        "graphs": {},
        "cases": [],
        "long_runs": [],
    }
    with TemporaryDirectory() as root:
        for key in args.graphs:
            start = time.perf_counter()
            graph = prepare(key, root, download=args.download) if args.rebuild else Graph(key)
            record["graphs"][key] = {
                "manifest": graph.manifest,
                "load_s": time.perf_counter() - start,
            }
            print(f"{key} graph {graph.id} verified", flush=True)
            for width in args.workers:
                case = validate_case(graph, width, args.backends, args.threads, args.seed)
                record["cases"].append(case)
                print(f"{key} {width} workers passed", flush=True)
            record["long_runs"].append(long_run(graph, args.backends, args.threads, args.seed))
            print(f"{key} recurrence passed", flush=True)
    if args.spikes:
        record["archived_replay"] = archived_replay()
        print("Archived v630 spike replay passed", flush=True)
    write_json(args.output, record)
    print(f"Saved verification to {args.output}")
