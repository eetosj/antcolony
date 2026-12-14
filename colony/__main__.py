"""Build, run and verify a connectome population from the project root."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .graphs import HOME, NAMES, ROOT, Graph, prepare
from .protocols import benchmark, provenance, run_trace, write_json
from .validation import validate


def positive(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def build(cuda):
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    for cmd in (
        [
            "cmake",
            "-S",
            ".",
            "-B",
            "build",
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCOLONY_CUDA={cuda.upper()}",
            f"-DPython_EXECUTABLE={sys.executable}",
        ],
        ["cmake", "--build", "build", "--parallel", "4"],
        ["ctest", "--test-dir", "build", "--output-on-failure"],
    ):
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    from .world.cli import add_world

    add_world(sub, positive)
    p = sub.add_parser("build", help="Compile native engine and run CTest")
    p.add_argument("--cuda", choices=["auto", "on", "off"], default="auto")

    p = sub.add_parser("prepare", help="Import pinned data, or validate existing packages")
    p.add_argument("graphs", choices=NAMES, nargs="+")
    p.add_argument("--download", action="store_true", help="Fetch missing raw tables")

    run = sub.add_parser("run", help="Record a neural pulse and recovery trial")
    run.add_argument("--graph", choices=NAMES, default="male")
    run.add_argument("--backend", choices=["auto", "cpu", "cuda", "reference"], default="auto")
    run.add_argument("--workers", type=positive, default=32)
    run.add_argument("--steps", type=positive, default=128)
    run.add_argument("--output", type=Path, help="New trace directory")
    replay = sub.add_parser(
        "replay", help="Recompute a saved trial and optionally export an offline viewer"
    )
    replay.add_argument("folder", type=Path)
    replay.add_argument("--backend", choices=["auto", "cpu", "cuda", "reference"], default="auto")
    replay.add_argument("--threads", type=positive, default=None)
    replay.add_argument("--exact", action="store_true", help="Require identical readings")
    replay.add_argument("--html", type=Path, help="Standalone HTML output")

    bench = sub.add_parser("benchmark", help="Measure synchronized neural latency")
    bench.add_argument("--steps", type=positive, default=100)
    bench.add_argument("--warmup", type=positive, default=10)
    verify = sub.add_parser("verify", help="Run full-graph numerical checks")
    verify.add_argument(
        "--rebuild", action="store_true", help="Reconstruct graphs in a clean temporary directory"
    )
    verify.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing inputs during rebuild or spike replay",
    )
    verify.add_argument(
        "--spikes", action="store_true", help="Also check the archived v630 spiking model"
    )

    for p in (verify, bench, run):
        p.add_argument(
            "--threads",
            type=positive,
            default=None,
            help="OpenMP threads, default respects OMP_NUM_THREADS",
        )
        p.add_argument("--seed", type=int, default=12096)
    for p in (verify, bench):
        p.add_argument("--graphs", nargs="+", choices=NAMES, default=list(NAMES))
        p.add_argument("--backends", nargs="+", choices=["cpu", "cuda"], default=["cpu"])
        p.add_argument(
            "--workers",
            type=positive,
            nargs="+",
            default=[1, 8, 32, 50, 65] if p is verify else [1, 8, 32, 50],
        )
        p.add_argument("--output", type=Path)
    args = parser.parse_args()
    if hasattr(args, "threads"):
        args.threads = args.threads or 0
    return args


def main():
    args = cli()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    if args.command == "world":
        from .world.cli import dispatch

        dispatch(args, stamp, build)
    elif args.command == "build":
        build(args.cuda)
    elif args.command == "prepare":
        for key in args.graphs:
            g = prepare(key, download=args.download)
            print(f"{key} | {g.n:,} neurons | {g.pairs:,} pairs | {g.id}")
    elif args.command == "run":
        folder = args.output or HOME / "traces" / (args.graph + "-" + stamp)
        if folder.exists():
            raise FileExistsError(f"Trace directory already exists at {folder}")
        run_trace(
            Graph(args.graph),
            args.backend,
            args.threads,
            args.workers,
            args.steps,
            args.seed,
            folder,
        )
    elif args.command == "replay":
        from .replay import replay

        replay(args.folder, args.backend, args.threads, args.exact, args.html)
    elif args.command == "verify":
        if args.spikes and args.download:
            from experiments.inputs import SOURCES

            for key, source in SOURCES["reference"].items():
                if key != "graph783":
                    source.path(download=True)
        args.output = args.output or HOME / ("verify-" + stamp + ".json")
        validate(args)
    elif args.command == "benchmark":
        path = args.output or HOME / ("benchmark-" + stamp + ".json")
        report = {
            "provenance": provenance(),
            "timing": "synchronized step including compact input, output and Python call",
            "runs": [],
        }
        for key in args.graphs:
            graph = Graph(key)
            for backend in args.backends:
                for workers in args.workers:
                    result = benchmark(
                        graph, backend, args.threads, workers, args.steps, args.warmup, args.seed
                    )
                    report["runs"].append(result)
                    print(
                        f"{key:5s} {backend:4s} {workers:5d} workers | median {result['median_ms']:.3f} ms | p95 {result['p95_ms']:.3f} ms",
                        flush=True,
                    )
        write_json(path, report)
        print(f"Saved timings to {path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
