"""Deterministic, explicit starting conditions for Phase 2 worlds."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from colony.graphs import ROOT
from colony.protocols import write_json
from colony.world import Feeder, Nest, Worker, World
from colony.world.arenas import fork_geometry
from colony.world.runner import make_scenario


def settings():
    return json.loads((ROOT / "world-results/lock-2.json").read_text())["settings"]


def stroke(tick, a, b, mass, label="Seed a measured surface mass"):
    return {
        "tick": tick,
        "kind": "stroke",
        "start": list(a),
        "end": list(b),
        "mass": mass,
        "label": label,
    }


def way(points, signal):
    return [
        stroke(0, a, b, round(math.dist(a, b) * signal, 8), "Initial trail")
        for a, b in zip(points, points[1:])
    ]


def corridor(graph="male"):
    params = settings()
    # The forced rotation is a scheduled input to the apparatus, never a response to food.
    world = World(
        [Worker(0, 12, 16, angle=0.06)],
        physics={
            **params["physics"],
            "width": 112,
            "height": 32,
            "seed": 8132,
            "max_yaw": 5.5,
            "lateral": 0.85,
            "forward": 3.6,
        },
        walls=[[1, 11, 111, 11], [1, 21, 111, 21]],
        feeders=[Feeder(1, 96, 16, radius=3)],
        nest=Nest(12, 16, 3, 1),
        baseline=params["baseline"],
    )
    interventions = [
        stroke(0, [4, 16], [105, 16], 151.5, "Place surface stripe"),
        dict(tick=120, kind="chemical", enabled=False, label="Remove chemical cue"),
        dict(tick=200, kind="chemical", enabled=True, label="Restore chemical cue"),
        dict(tick=600, kind="rotate", worker=0, radians=math.pi, label="External rotation by 180°"),
        dict(tick=810, kind="receptors", enabled=False, label="Silence every input"),
        dict(tick=925, kind="receptors", enabled=True, label="Reconnect receptors"),
    ]
    return make_scenario(
        "One worker in a straight corridor",
        world,
        1100,
        description="A single fly connectome receives local cues. External rotation and disconnection test how neural activity affects steering.",
        controller={"kind": "neural", "graph": graph, "delay": 1, "noise": 0.10},
        interventions=interventions,
        stride=5,
        field_stride=20,
    )


def twin_arms(chemical=True):
    s = settings()
    physics = {
        **s["physics"],
        "width": 80,
        "height": 80,
        "seed": 455,
        "chemical": chemical,
        "mark_rate": 0,
    }
    w = World(
        [Worker(0, 18, 40)],
        physics=physics,
        baseline=s["baseline"],
        walls=fork_geometry("symmetric30"),
        feeders=[Feeder(1, 61.65, 52.5), Feeder(2, 61.65, 27.5)],
        nest=Nest(14, 40, 2, 2),
    )
    changes = way([[13, 40], [40, 40], [61.65, 52.5]], 2)
    return make_scenario(
        "Equal arms" + (" with a trail" if chemical else " without chemical sensing"),
        w,
        900,
        description="Analytical comparison with matched feeder quality and equal corridor lengths.",
        interventions=changes,
        stride=5,
        field_stride=10,
    )


def arena(population=8, *, seed=26491, steps=2500, graph="male", dense=False, comparison=False):
    """Fixed geometry with preloaded and hungry workers. No roles assigned."""
    params = settings()
    rng = np.random.default_rng(seed)
    pop = []
    # Contact at a nest with finite remaining storage is one starting condition.
    # No exchange is forced. Every body keeps all six action channels.
    starts = [
        (20, 42, math.pi, 0.23),
        (21.5, 42, 0.0, 0.0),
        (110, 24, 0.0, 0.0),
        (113, 60, 0.0, 0.0),
        (30, 39, 0.0, 0.04),
        (43, 46, 0.45, 0.0),
        (101, 24, math.pi, 0.24),
        (99, 60, math.pi, 0.22),
    ]

    def sites():
        spacing = 1.65 if dense else 5.7
        columns = 12 if dense else 22
        for k in range(500):
            x = (14.0 if dense else 10.0) + spacing * (k % columns)
            y = (34.0 if dense else 8.0) + (1.65 if dense else 4.4) * (k // columns)
            if y >= 81:
                break
            if (54 < x < 88 and 36 < y < 48) or (abs(x - 72) < 1.3 and (y < 18 or y > 66)):
                continue
            if all(math.hypot(x - a, y - b) > 1.3 for a, b, _, _ in starts):
                yield x, y

    available = sites()
    for i in range(population):
        if i < len(starts):
            x, y, a, v = starts[i]
        else:
            try:
                x, y = next(available)
            except StopIteration as exc:
                raise ValueError("Choose a smaller population for this apparatus") from exc
            a = float(rng.uniform(-math.pi, math.pi))
            v = float(rng.uniform(0.0, 0.26))
        pop.append(
            Worker(
                i,
                x,
                y,
                a,
                volume=v,
                concentration=0.7 if v else 0.0,
                intake_scale=float(np.exp(0.18 * rng.normal())),
                speed_scale=float(np.exp(0.20 * rng.normal())),
                turn_scale=float(np.exp(0.11 * rng.normal())),
            )
        )
    walls = [
        [56, 38, 86, 38],
        [86, 38, 86, 46],
        [86, 46, 56, 46],
        [56, 46, 56, 38],
        [72, 0, 72, 16],
        [72, 68, 72, 84],
    ]
    physics = {
        **params["physics"],
        "seed": seed,
        "width": 144,
        "height": 84,
        "max_yaw": 5.5,
        "forward": 3.6,
        "lateral": 0.85,
        "mark_rate": 0.7,
        "marks_per_mm": True,
        "mark_mass": 0.65,
        "half_life": 1800.0,
    }
    world = World(
        pop,
        physics=physics,
        baseline=params["baseline"],
        walls=walls,
        feeders=[
            Feeder(1, 116, 24, radius=4, volume=0.42, slots=2, concentration=0.7),
            Feeder(2, 116, 60, radius=4, volume=0.42, slots=2, concentration=0.7),
        ],
        nest=Nest(20, 42, 6, 0.55),
    )
    start = way([[20, 42], [39, 42], [54, 24], [116, 24]], 1.2)
    start += way([[39, 42], [54, 60], [116, 60]], 0.5)
    changes = [
        *start,
        dict(
            tick=int(0.28 * steps),
            kind="replace",
            source=2,
            volume=0.42,
            concentration=0.45,
            label="Replace upper solution locally",
        ),
        dict(tick=int(0.44 * steps), kind="consume", volume=0.06, label="Consume from store"),
        dict(tick=int(0.59 * steps), kind="clear", label="Erase surface signal"),
        dict(
            tick=int(0.79 * steps),
            kind="refill",
            source=1,
            volume=0.2,
            concentration=0.7,
            label="Refill lower source",
        ),
    ]
    controller = (
        {"kind": "comparison"}
        if comparison
        else {"kind": "neural", "graph": graph, "noise": 0.17, "delay": 1}
    )
    return make_scenario(
        "Two feeders and a finite nest",
        world,
        steps,
        controller=controller,
        description="A physical systems test with seeded trails and measured wiring in each neural worker. Starting loads, stocks and perturbations are experimental inputs.",
        interventions=changes,
        stride=5,
        field_stride=20,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    opt = cli.parse_args()
    for name, spec in {
        "arena": arena(),
        "corridor": corridor(),
        "fork": twin_arms(),
        "fork-off": twin_arms(False),
        "performance": arena(32, steps=60000, dense=True),
    }.items():
        write_json(opt.output / (name + ".json"), spec)
