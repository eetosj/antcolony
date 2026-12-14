"""Run a recorded world at fixed dt and summarize timing, movement and GPU telemetry."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from colony.protocols import write_json
from colony.world.archive import inspect, record
from colony.world.runner import Experiment

from .world_scenarios import arena


@contextmanager
def meter(path):
    if path is None:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        process = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,memory.free,memory.used,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,nounits",
                "-lms",
                "500",
            ],
            stdout=stream,
        )
        try:
            time.sleep(1.0)
            if process.poll() is not None:
                raise RuntimeError("Unable to start GPU memory sampling")
            yield
        finally:
            process.terminate()
            process.wait()


def device_summary(path):
    with path.open() as f:
        rows = list(csv.reader(f))
    if len(rows) < 3:
        raise ValueError("Incomplete GPU telemetry")
    x = np.array([r[1:] for r in rows[1:]], float)
    start = x[0, 0]
    peak = float(start - x[:, 0].min())
    return dict(
        sample_count=len(x),
        poll_ms=500,
        start_free_mib=start,
        peak_increase_mib=peak,
        fraction=peak / start,
        peak_temperature_c=x[:, 3].max(),
        median_utilization_pct=np.median(x[:, 2]),
        median_power_w=np.median(x[:, 4]),
        memory_under_80pct=bool(peak < 0.8 * start),
        scope="Device-wide sampled increase over prelaunch usage. Other processes can change it. Short spikes can be missed.",
    )


def longest(mask, dt):
    # Runs of consecutive sampled states, in per-worker seconds.
    starts = np.where(~mask, np.arange(len(mask))[:, None], -1)
    count = np.arange(len(mask))[:, None] - np.maximum.accumulate(starts, axis=0)
    return count.max(axis=0) * dt


def movement(folder, manifest, scenario):
    n = len(manifest["initial"])
    names = ["speed", "wall", "collision", "intake", "waiting", "exchange", "turn", "thrust"]
    frames = pq.read_table(folder / "frames.parquet", columns=names)
    a = {k: frames[k].to_numpy().reshape(-1, n) for k in names}
    speed = a["speed"]
    free = (a["intake"] == 0) & (a["waiting"] == 0) & (a["exchange"] == 0)
    pushing = (a["thrust"] > 0.1) & (speed < 2) & free
    stride = manifest["dt"] * scenario["stride"]
    longest_stall = longest(pushing, stride)
    moving = speed[free]
    return dict(
        samples=int(speed.size),
        interval_s=stride,
        speed_mm_s_p10_median_p90=np.quantile(speed, [0.1, 0.5, 0.9]).tolist(),
        nontransaction_speed_mm_s_p10_median_p90=np.quantile(moving, [0.1, 0.5, 0.9]).tolist()
        if moving.size
        else None,
        fraction_stationary=float(np.mean(speed < 2)),
        fraction_wall=float(a["wall"].mean()),
        fraction_collision=float(a["collision"].mean()),
        fraction_turn_saturated=float(np.mean(abs(a["turn"]) > 0.999)),
        fraction_pushing=float(np.mean(pushing)),
        fraction_pushing_near_barrier=float(np.mean(pushing & ((a["wall"] + a["collision"]) > 0))),
        longest_push_s_median=float(np.median(longest_stall)),
        longest_push_s_max=float(longest_stall.max()),
        workers_pushing_10s=int((longest_stall >= 10).sum()),
        definition="Pushing = speed below 2 mm/s, thrust above 0.1, no intake, exchange or queue. Durations approximate from sampled frames.",
    )


def report(folder, layout, samples=None):
    m, spec = inspect(folder)
    summary = json.loads((folder / "summary.json").read_text())
    perf = m["performance"]
    stats = perf["synchronized_step"]
    ns = np.load(folder / "timing_ns.npy", allow_pickle=False)
    if ns.shape != (m["stop"] - m["start"], 3) or int(np.sum(ns < 0)):
        raise ValueError("Invalid timing array")
    seconds = (m["stop"] - m["start"]) * m["dt"]
    workers = summary["population"]
    measures = dict(
        source=m["source"],
        provenance=m["provenance"],
        experiment=m["scenario_sha256"],
        controller=m["engine"].get("controller_id"),
        runtime=m["engine"].get("runtime"),
        graph=spec["controller"].get("graph"),
        run=m["run"],
        layout=layout,
        seed=m["seed"],
        workers=workers,
        simulated_seconds=seconds,
        dt=m["dt"],
        timing=perf,
        over_10_ms=int(np.count_nonzero(ns.sum(axis=1) > 10000000)),
        timing_by_quarter=[
            np.percentile(group, [50, 95, 99, 100]).tolist()
            for group in np.array_split(ns.sum(axis=1) * 1e-6, 4)
        ],
        timing_by_quarter_columns=["p50_ms", "p95_ms", "p99_ms", "max_ms"],
        movements=movement(folder, m, spec),
        event_counts=summary["events"],
        accounting=summary["accounting"],
        artifact_sha256=m["sha256"],
        bytes=sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),
    )
    if samples:
        measures["gpu"] = device_summary(samples)
    if workers == 32 and seconds >= 600 and m["dt"] == 0.01:
        measures["realtime_budget_met"] = perf["wall_rate"] >= 1 and stats["p95_ms"] <= 10
    if workers == 50 and m["dt"] == 0.01:
        measures["within_2x_wall_rate"] = perf["wall_rate"] >= 0.5
        measures["full_hour_measured"] = seconds >= 3600
    return measures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--samples",
        type=Path,
        help="Record GPU telemetry here, or read existing CSV with --inspect",
    )
    parser.add_argument("--inspect", action="store_true", help="Summarize an existing archive")
    parser.add_argument("--layout", choices=["clustered", "spread"], required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--graph", choices=["male", "fafb"], default="male")
    parser.add_argument("--backend", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--seed", type=int, default=26491)
    parser.add_argument(
        "--comparison",
        action="store_true",
        help="Substitute the explicitly labeled local comparison",
    )
    args = parser.parse_args()
    if not args.inspect:
        if args.archive.exists():
            raise FileExistsError(args.archive)
        spec = arena(
            args.workers,
            seed=args.seed,
            steps=args.steps,
            graph=args.graph,
            dense=args.layout == "clustered",
            comparison=args.comparison,
        )

        def progress(t, wall):
            if t % 4096 == 0 or t == args.steps:
                print(f"{t}/{args.steps} steps in {wall:.1f} wall seconds", flush=True)

        with meter(args.samples):
            exp = Experiment(spec, backend=args.backend)
            record(exp, args.archive, progress=progress)
    result = report(args.archive, args.layout, args.samples)
    write_json(args.output, result)
    print(result["run"], result["timing"]["synchronized_step"], result["timing"]["wall_rate"])


if __name__ == "__main__":
    main()
