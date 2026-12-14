"""Freeze and evaluate the predeclared Phase 2 comparison screens."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from colony.graphs import ROOT
from colony.protocols import write_json
from colony.world.arenas import FORK_TYPES, corridor, score_fork
from colony.world.evaluation import junction_population, track_population
from colony.world.model import F, defaults, file_hash, fingerprint
from experiments.ant_data import travel
from experiments.inputs import SOURCES

PROTOCOL = "a6bf56d780531aaf4794a72ab3f390a2b04e5a8af3f20ecaf80878727b46b8cc"
FILES = [
    "engine/include/colony/world.hpp",
    "engine/src/comparison.cpp",
    "engine/src/world.cpp",
    "engine/src/motion.cpp",
    "engine/src/field.cpp",
    "engine/src/world_bindings.cpp",
    "colony/world/model.py",
    "colony/world/arenas.py",
    "colony/world/evaluation.py",
    "experiments/world_calibration.py",
    "experiments/ant_data.py",
    "experiments/world_validation.py",
]


def freeze(path, round_no=0):
    if path.exists():
        raise FileExistsError(path)
    if file_hash(ROOT / "docs/phase2-protocol.md") != PROTOCOL:
        raise ValueError("Protocol changed")
    development = ROOT / "world-results/calibration.json"
    sweep = json.loads(development.read_text())
    candidate = min(sweep["rows"], key=lambda d: d["loss"])
    if candidate != sweep["best"]:
        raise ValueError("Mismatch in selection rule")
    physics, policy = defaults()
    settings = candidate["parameters"]
    specs = {
        "physics": {**physics, **settings["physics"]},
        "baseline": {**policy, **settings["baseline"]},
        "variation": settings["variation"],
    }
    # Seeds depend on the trial and are inserted by the protocol.
    specs["physics"].pop("seed")
    record = {
        "protocol": PROTOCOL,
        "round": round_no,
        "calibration_sha256": file_hash(development),
        "settings": specs,
        "hashes": {f: file_hash(ROOT / f) for f in FILES},
        "seeds": {
            k: v + 100000 * round_no
            for k, v in {"tracking": 2410001, "forks": 2420001, "corridor": 2430001}.items()
        },
    }
    record["id"] = fingerprint(record)
    write_json(path, record)
    print(f"Frozen {record['id']} at {path}")


def check_lock(lock):
    record = json.loads(lock.read_text())
    key = record.pop("id")
    if fingerprint(record) != key or record["protocol"] != PROTOCOL:
        raise ValueError("Unrecognized freeze")
    if file_hash(ROOT / "docs/phase2-protocol.md") != PROTOCOL:
        raise ValueError("Protocol changed")
    for f in FILES:
        if file_hash(ROOT / f) != record["hashes"][f]:
            raise ValueError(f"{f} differs from the frozen version")
    record["id"] = key
    return record


def reference(download):
    files = {k: SOURCES["ants"][k].path(download=download) for k in ("visits", "tracks")}
    data = {}
    for name, donors in [("development", [2, 16]), ("reserved", [9, 34])]:
        data[name] = {
            "donors": donors,
            "by_confidence": {str(t): travel(files, t, donors) for t in (0.9, 0.95, 0.975)},
        }
    data["sha256"] = {k: SOURCES["ants"][k].sha256 for k in files}
    counts = [data[k]["by_confidence"]["0.95"] for k in ("development", "reserved")]
    if sum(c["displacement_speed_mm_s"]["total"] for c in counts) != 31173:
        raise ValueError("Tracking reference reconstruction differs")
    if sum(c["moving_pair_absolute_turn_deg"]["total"] for c in counts) != 16171:
        raise ValueError("Movement reference reconstruction differs")
    return data


def corridor_trials(settings, seed, n=250):
    rows = []
    matched = 0
    examples = {}
    for i in range(n):
        for active in (True, False):
            trajectories = []
            for side in [1, -1]:
                world = corridor(seed + i, side, active, settings["baseline"], settings["physics"])
                trace = world.comparison(600, events=False).frames
                if world.physics["chemical"] != active or world.physics["mark_rate"] != 0:
                    raise ValueError("Corridor control override lost")
                if not active and np.any(trace[:, :, [F.TRAIL_L, F.TRAIL_R]]):
                    raise ValueError("Chemical control received trail samples")
                arm, tick = score_fork(trace, "symmetric30", side)
                trajectories.append(trace)
                rows.append(
                    dict(
                        seed=seed + i,
                        chemical=active,
                        side=side,
                        arm=arm,
                        tick=tick,
                        arrived=bool(np.any(trace[:, :, F.FOOD])),
                        amount=float(trace[-1, 0, F.VOLUME]),
                    )
                )
                if i < 5:
                    examples[f"{seed + i}_{int(active)}_{side}"] = trace[9::10, 0, :][
                        :, [F.X, F.Y]
                    ].tolist()
            if not active and np.array_equal(*trajectories):
                matched += 1
    result = {"paired_no_chemical_identical": matched, "seeds": n, "trajectories": examples}
    for active in (True, False):
        items = [r for r in rows if r["chemical"] == active]
        first = sum(r["arm"] == "first" for r in items)
        second = sum(r["arm"] == "second" for r in items)
        result["on" if active else "off"] = {
            "toward_mark": first,
            "other": second,
            "failures": len(items) - first - second,
            "toward_mark_fraction": first / (first + second) if first + second else None,
            "arrivals": sum(r["arrived"] for r in items),
            "any_intake": sum(r["amount"] > 0 for r in items),
        }
    result["passed"] = matched == n and result["on"]["toward_mark"] > result["on"]["other"]
    return result, rows


def fork_job(args):
    p, seed, kind, marked = args
    return junction_population(p, seed, kind, marked)


def screen(lock, folder, jobs, download=False):
    if folder.exists():
        raise FileExistsError(folder)
    freeze = check_lock(lock)
    p = freeze["settings"]
    seeds = freeze["seeds"]
    folder.mkdir(parents=True)
    write_json(folder / "frozen.json", freeze)
    tests = [
        (p, seeds["forks"] + j * 1000, kind, marked)
        for j, (kind, marked) in enumerate((kind, m) for kind in FORK_TYPES for m in (False, True))
    ]
    with ProcessPoolExecutor(jobs) as pool:
        movements = pool.submit(track_population, p, seeds["tracking"])
        crossings = [pool.submit(fork_job, t) for t in tests]
        control = pool.submit(corridor_trials, p, seeds["corridor"])
        targets = pool.submit(reference, download)
        tracking = movements.result()
        print("tracking", tracking["checks"], flush=True)
        write_json(folder / "tracking.json", tracking)
        forks = []
        trials = []
        for future in crossings:
            result = future.result()
            print(result["geometry"], result["marked"], result["checks"], flush=True)
            for row in result.pop("rows"):
                trials.append({**row, "geometry": result["geometry"], "uniform": result["marked"]})
            forks.append(result)
        pq.write_table(pa.Table.from_pylist(trials), folder / "choices.parquet", compression="zstd")
        write_json(folder / "forks.json", forks)
        corridor_summary, rows = control.result()
        print("corridor", corridor_summary["passed"], flush=True)
        write_json(folder / "corridor.json", corridor_summary)
        pq.write_table(pa.Table.from_pylist(rows), folder / "corridor.parquet", compression="zstd")
        write_json(folder / "observations.json", targets.result())
    checks = {
        "tracking": tracking["pass"],
        "forks": all(r["passed"] for r in forks),
        "corridor": corridor_summary["passed"],
    }
    write_json(
        folder / "report.json",
        {
            "id": freeze["id"],
            "checks": checks,
            "passed": all(checks.values()),
            "output_sha256": {f.name: file_hash(f) for f in folder.iterdir()},
        },
    )
    print(checks, flush=True)
    if not all(checks.values()):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    p = commands.add_parser("freeze")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--round", type=int, default=0)
    p = commands.add_parser("evaluate")
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.cmd == "freeze":
        freeze(args.out, args.round)
    else:
        screen(args.lock, args.out, args.jobs, args.download)


if __name__ == "__main__":
    main()
