"""Freeze and evaluate the single-worker controller. Never runs the analytical policy."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from colony import Graph
from colony.graphs import ROOT, digest
from colony.protocols import provenance, write_json
from colony.world.arenas import corridor as junction
from colony.world.arenas import score_fork
from colony.world.compass import CALIBRATION, Compass
from colony.world.model import FRAME, F, file_hash, fingerprint
from experiments.compass_probes import darkness, pulses
from experiments.compass_scenarios import PHYSICS, STEPS, trial

N = 32
CONDITIONS = ("intact", "travel", "taste", "nest")


def freeze(round_id):
    """Pin all simulating and scoring code, the calibration and the predeclared protocol."""
    if round_id < 0:
        raise ValueError("Invalid round")
    files = [
        ROOT / "docs/phase3-protocol.md",
        CALIBRATION,
        ROOT / "CMakeLists.txt",
        ROOT / "colony/brain.py",
        ROOT / "colony/graphs.py",
        ROOT / "experiments/world_readout.py",
        *sorted((ROOT / "experiments").glob("compass_*.py")),
        *(
            ROOT / "colony/world" / (name + ".py")
            for name in ("model", "runner", "neural", "compass", "arenas")
        ),
        *(p for p in (ROOT / "engine").rglob("*") if p.suffix in (".hpp", ".cpp", ".cu", ".in")),
    ]
    record = dict(
        round=round_id,
        seed=3_100_001 + 100_000 * round_id,
        hashes={str(p.relative_to(ROOT)): file_hash(p) for p in files},
    )
    return dict(**record, id=fingerprint(record))


def simulate(net, worlds, steps):
    """Batch independent single-worker worlds only along the brain's worker axis."""
    n = len(worlds)
    f = np.empty((steps, n, len(FRAME)))
    ns = np.empty(steps, np.int64)
    for t in range(steps):
        start = time.perf_counter_ns()
        observed = np.concatenate([w.observe() for w in worlds])
        u, *_ = net.advance(observed)
        for i, world in enumerate(worlds):
            f[t, i] = world.step(u[i : i + 1], events=False).frames[0, 0]
        ns[t] = time.perf_counter_ns() - start
    if (
        not np.isfinite(f).all()
        or any(w.ticks != steps for w in worlds)
        or net.brain.ticks != steps
    ):
        raise ValueError("Invalid recording or clock")
    return f, ns


def branches(graph, backend, seed, *, out=None):
    trials = []
    poses = []
    for cut in (False, True):
        for side in (-1, 1):
            worlds = [junction(seed + i, side, physics=PHYSICS) for i in range(N)]
            net = Compass(graph, range(N), 0.01, backend=backend, seed=seed)
            if cut:
                net.intervene("receptors", enabled=False, channels=["trail_l", "trail_r"])
            f, _ = simulate(net, worlds, 600)
            for i in range(N):
                arm, tick = score_fork(f[:, i : i + 1], "symmetric30", side)
                pose = f[:, i, F.X : F.YAW + 1]
                poses.append(pose.copy())
                trials.append(
                    dict(
                        seed=seed + i,
                        side=side,
                        cut=cut,
                        arm=arm,
                        tick=tick,
                        pose_sha256=digest(pose),
                    )
                )
    if out is not None:
        np.savez_compressed(out / "branches.npz", poses=np.stack(poses))
    counts = [
        sum(t["arm"] == "first" for t in trials if t["side"] == side and not t["cut"])
        for side in (-1, 1)
    ]
    pairs = [
        len({t["pose_sha256"] for t in trials if t["cut"] and t["seed"] == seed + i}) == 1
        for i in range(N)
    ]
    return dict(
        passed=sum(counts) >= 1.5 * N and min(counts) >= 2 * N / 3 and all(pairs),
        right_correct=counts[0],
        left_correct=counts[1],
        identical_pairs=sum(pairs),
        trials=trials,
    )


def first(mask):
    indexes = np.flatnonzero(mask)
    return int(indexes[0] + 1) if indexes.size else None


def trip(world, f, info):
    """Check all per-tick changes in addition to the native two-component balance."""
    ledger = world.ledger()
    feeder, worker = world.feeders[0], world.workers[0]
    if worker.volume or world.nest.volume or feeder.refill or world.n != 1:
        raise ValueError("Unexpected supply")
    intake = f[:, F.INTAKE]
    store = -f[:, F.EXCHANGE]
    if (
        np.any(intake < 0)
        or np.any(store < 0)
        or np.any((intake > 0) & (store > 0))
        or np.any(intake > f[:, F.FOOD] * world.dt * world.physics["intake_rate"] + 1e-10)
        or np.any(store > f[:, F.NEST] * world.dt * world.physics["store_rate"] + 1e-10)
    ):
        raise ValueError("Invalid or nonlocal transaction")
    q = np.array([1.0, feeder.concentration])
    np.testing.assert_allclose(
        np.cumsum(intake - store)[:, None] * q, f[:, [F.VOLUME, F.SUGAR]], rtol=1e-8, atol=1e-9
    )
    np.testing.assert_allclose(ledger["stored"], store.sum() * q, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(
        ledger["sources"], (feeder.volume - intake.sum()) * q, rtol=1e-8, atol=1e-9
    )
    arrival = first(intake > 0)
    departure = first((f[:, F.TICK] > (arrival or len(f))) & (f[:, F.FOOD] == 0))
    unload = first(store > 0)
    success = first(np.cumsum(store) >= worker.capacity / 2)
    if success and not (
        arrival and departure and unload and arrival < departure <= unload <= success
    ):
        raise ValueError("Invalid event sequence")
    low = (f[:, F.SPEED] < 0.1) & (f[:, F.THRUST] > 0.1)
    edges = np.diff(np.r_[False, low, False].astype(int))
    longest = int(np.max(np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1), initial=0))
    return dict(
        **info,
        worker=worker.id,
        capacity=worker.capacity,
        concentration=feeder.concentration,
        max_speed_mm_s=world.physics["max_speed"],
        peak_speed_mm_s=float(np.max(f[:, F.SPEED])),
        initial_angle=worker.angle,
        world=world.id,
        first_drink=arrival,
        first_exit=departure,
        first_store=unload,
        half_crop=success,
        intake=float(intake.sum()),
        stored=ledger["stored"],
        low_motion_ticks=int(low.sum()),
        longest_low_motion=longest,
        trajectory_sha256=digest(f),
    )


def journeys(graph, backend, seed, condition, out):
    layouts = [trial(seed + i, i) for i in range(N)]
    worlds = []
    for w, strokes, _ in layouts:
        for stroke in strokes:
            w.intervene("stroke", **{k: stroke[k] for k in ("start", "end", "mass")})
        worlds.append(w)
    net = Compass(graph, [w.workers[0].id for w in worlds], 0.01, seed=seed, backend=backend)
    if condition != "intact":
        net.intervene(
            "circuit" if condition == "travel" else "receptors", enabled=False, channels=[condition]
        )
    f, ns = simulate(net, worlds, STEPS)
    trials = [trip(w, f[:, i], info) for i, (w, _, info) in enumerate(layouts)]
    # Retain exact per-tick accounting plus the contact flags and poses at 10 Hz.
    for name, stride, columns in (
        ("ledger", 1, (F.TICK, F.WORKER, F.FOOD, F.NEST, F.INTAKE, F.EXCHANGE)),
        ("poses", 10, (F.TICK, F.WORKER, F.X, F.Y, F.ANGLE, F.VOLUME, F.SUGAR)),
    ):
        table = {}
        for j in columns:
            data = f[stride - 1 :: stride, :, j].ravel()
            if j in (F.TICK, F.WORKER, F.FOOD, F.NEST):
                data = data.astype(np.int32)
            table[FRAME[j]] = data
        pq.write_table(
            pa.table(table),
            out / f"{condition}-{name}.parquet",
            compression="zstd",
            use_dictionary=False,
        )
    np.save(out / f"{condition}-ns.npy", ns, allow_pickle=False)
    scores = [
        sum(bool(t["half_crop"]) for t in trials if bool(t["bend"]) == k) for k in (False, True)
    ]
    ms = ns / 1e6
    return dict(
        straight=scores[0],
        bent=scores[1],
        deliveries=sum(scores),
        trials=trials,
        timing=dict(
            p95_ms=float(np.percentile(ms, 95)),
            p99_ms=float(np.percentile(ms, 99)),
            max_ms=float(ms.max()),
            over_10_ms=int(sum(ms > 10)),
            wall_s=float(ms.sum() / 1000),
            wall_rate=float(STEPS * 10 / ms.sum()),
        ),
    )


def evaluate(lock, backend, out):
    if lock != freeze(lock["round"]):
        raise ValueError("Experiment source or parameters changed since freeze")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "frozen.json", lock)
    graph = Graph("male")
    seed = lock["seed"]
    report = dict(id=lock["id"], graph=graph.id, backend=backend, system=provenance())
    checks = {}
    for name, func, args in (
        ("pulses", pulses, ()),
        ("darkness", darkness, (seed,)),
        ("branches", branches, (seed + 1000,)),
    ):
        record = func(graph, backend, *args, **({} if name == "pulses" else {"out": out}))
        write_json(out / (name + ".json"), record)
        checks[name] = record["passed"]
        print(name, checks[name], flush=True)
    records = {}
    for condition in CONDITIONS:
        record = journeys(graph, backend, seed + 2000, condition, out)
        write_json(out / (condition + ".json"), record)
        records[condition] = record
        print(condition, record["deliveries"], record["timing"], flush=True)
    intact = records["intact"]
    checks["return"] = intact["deliveries"] >= 24 and min(intact["straight"], intact["bent"]) >= 10
    checks["taste"] = all(t["intake"] == 0 for t in records["taste"]["trials"])
    checks["nest"] = all(t["stored"] == [0, 0] for t in records["nest"]["trials"])
    checks["travel"] = records["travel"]["deliveries"] < intact["deliveries"]
    if freeze(lock["round"]) != lock:
        raise ValueError("Experiment changed during evaluation")
    report.update(
        checks=checks,
        passed=all(checks.values()),
        output_sha256={p.name: file_hash(p) for p in sorted(out.iterdir())},
    )
    write_json(out / "report.json", report)
    print(checks, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["freeze", "evaluate"])
    cli.add_argument("--round", type=int, default=0)
    cli.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    cli.add_argument("--lock", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    opt = cli.parse_args()
    if opt.command == "freeze":
        if opt.lock.exists():
            cli.error("Use a new lock file")
        write_json(opt.lock, freeze(opt.round))
    else:
        if opt.out is None:
            cli.error("Provide a new output directory")
        evaluate(json.loads(opt.lock.read_text()), opt.backend, opt.out)
