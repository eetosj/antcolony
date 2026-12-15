"""CLI for headless simulation, exact replay and read-only inspection."""

from __future__ import annotations

import argparse
import json
import webbrowser
from pathlib import Path

from ..graphs import HOME, NAMES, prepare
from .model import ACT


def add_world(sub, positive):
    w = sub.add_parser("world", help="Run, inspect or replay a fixed-step arena")
    commands = w.add_subparsers(dest="operation", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--setup", action="store_true", help="Build the engine and fetch missing pinned graph files"
    )
    common.add_argument("--backend", choices=["auto", "cpu", "cuda", "reference"], default="auto")
    common.add_argument("--threads", type=positive)
    common.add_argument(
        "--output", type=Path, help="New run directory under .colony/trials by default"
    )
    common.add_argument("--until", type=positive, help="Stop at this absolute tick")
    common.add_argument(
        "--checkpoint-tick", type=positive, help="Save middle.npz at this absolute tick"
    )
    run = commands.add_parser("run", parents=[common], help="Write a new experiment archive")
    scenarios = "arena, corridor, return, fork, fork-off, performance or a JSON path"
    run.add_argument("scenario", help=scenarios)
    live = commands.add_parser("live", parents=[common], help="Watch and record a local simulation")
    live.add_argument("scenario", nargs="?", default="arena", help=scenarios)
    live.add_argument(
        "--port", type=int, default=0, help="Loopback port, chosen automatically by default"
    )
    live.add_argument("--open", action="store_true", help="Launch the viewer in a browser")
    live.add_argument("--autoplay", action="store_true", help="Start without waiting for Play")
    live.add_argument("--speed", choices=["0.1", "0.5", "1", "2", "5", "10", "max"], default="1")
    live.add_argument(
        "--exit-on-finish", action="store_true", help="Close the server after recording"
    )
    run.add_argument(
        "--chunk", type=positive, default=256, help="Batch this many steps per disk write"
    )
    run.add_argument("--resume", type=Path, help="Continue a saved experiment checkpoint")
    run.add_argument(
        "--fork", action="store_true", help="With --resume, allow new future interventions"
    )
    run.add_argument("--checkpoint", action="store_true", help="Save an end.npz checkpoint")
    run.add_argument(
        "--no-fields", action="store_true", help="Omit surface grids, retain local readings"
    )
    run.add_argument("--no-profile", action="store_true", help="Omit per-step timing")
    replay = commands.add_parser("replay", help="Export a self-contained offline HTML replay")
    replay.add_argument("folder", type=Path)
    replay.add_argument("--html", type=Path, help="Defaults to <run>.html beside the archive")
    replay.add_argument(
        "--verify",
        action="store_true",
        help="Rerun all decisions with the recorded backend and compare",
    )
    replay.add_argument(
        "--open", action="store_true", help="Open the exported file in the default browser"
    )
    replay.add_argument("--from-tick", type=int, help="First frame to include")
    replay.add_argument("--to-tick", type=positive, help="Last frame to include")
    audit = commands.add_parser("verify", help="Recompute all steps and compare archive contents")
    audit.add_argument("folder", type=Path)
    trace = commands.add_parser("trace", help="Explain one recorded actuator and list its cell IDs")
    trace.add_argument("folder", type=Path)
    trace.add_argument("--worker", type=int, required=True)
    trace.add_argument("--tick", type=positive, required=True)
    trace.add_argument("--action", choices=ACT, default="turn")
    trace.add_argument("--output", type=Path, help="Write JSON here instead of stdout")


def dispatch(args, stamp, build):
    from .archive import record, verify
    from .runner import Experiment, load_scenario

    if args.operation in ("run", "live"):
        if args.operation == "run" and args.fork and not args.resume:
            raise ValueError("--fork requires --resume")
        folder = args.output or HOME / "trials" / stamp
        if folder.exists():
            raise FileExistsError(f"Run directory already exists at {folder}")
        spec = load_scenario(args.scenario)
        if args.setup:
            build({"cpu": "off", "reference": "off", "cuda": "on"}.get(args.backend, "auto"))
            controller = spec["controller"]
            if controller["kind"] == "neural":
                graph = controller["graph"]
                if graph not in NAMES:
                    raise ValueError("Unknown graph")
                prepare(graph, download=True)
        exp = Experiment(spec, backend=args.backend, threads=args.threads)
        if args.operation == "live":
            from .live import launch

            return launch(exp, folder, args)
        if args.resume:
            exp.load(args.resume, fork=args.fork)
        end = args.until or exp.steps
        print(
            f"{exp.title} | {exp.world.n} workers | {exp.controller['kind']} | {end - exp.ticks} ticks",
            flush=True,
        )
        previous = 0

        def progress(t, wall):
            nonlocal previous
            if wall - previous >= 10:
                previous = wall
                print(f"{t:,} of {end:,} ticks recorded in {wall:.1f} s", flush=True)

        m = record(
            exp,
            folder,
            until=args.until,
            chunk=args.chunk,
            profile=not args.no_profile,
            checkpoint=args.checkpoint,
            checkpoint_tick=args.checkpoint_tick,
            fields=not args.no_fields,
            progress=progress,
        )
        print(
            f"Recorded {m['run']} at {folder} | {m['event_count']:,} events | {m['performance']['wall_rate']:.2f}× real time"
        )
        import shlex

        print(f"python -m colony world replay {shlex.quote(str(folder))} --open")
    elif args.operation == "trace":
        from .trace import trace

        report = trace(args.folder, args.tick, args.worker, args.action)
        text = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x") as f:
                print(text, file=f)
        else:
            print(text)
    else:
        if args.operation == "verify" or args.verify:
            print(f"Verified {verify(args.folder)}")
        if args.operation == "replay":
            from .viewer import export_html

            path = args.html or args.folder.with_name(args.folder.name + ".html")
            export_html(args.folder, path, first=args.from_tick, last=args.to_tick)
            print(f"Offline replay saved to {path}")
            if args.open:
                webbrowser.open(path.resolve().as_uri())
