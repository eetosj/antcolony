"""One-trip arenas. All geometry and scorekeeping stay on the experiment side."""

from __future__ import annotations

import math

import numpy as np

from colony.world.arenas import unit
from colony.world.compass import ADAPTER
from colony.world.model import Feeder, Nest, Worker, World
from colony.world.runner import make_scenario

PHYSICS = dict(forward=3.0, lateral=0.8, max_yaw=7.0)
STEPS = 12_000


def corridor(seed, bend, gap, *, batch_seed=None, open_end=False):
    """Two mitred segments. An open end removes the potential turn cue behind the feeder."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-np.pi, np.pi)
    delta = bend * math.radians(rng.uniform(14, 36))
    width = rng.uniform(4.8, 7.2)
    a, b = rng.uniform(18, 30, 2)
    u, v = unit(theta), unit(theta + delta)
    middle = np.array([45.0, 45.0])
    start, end = middle - a * u, middle + b * v

    def left(f):
        return np.array([-f[1], f[0]])

    walls, caps = [], [[], []]
    for sign in (-1, 1):
        radius = sign * width / 2
        origin = start - 4.5 * u + radius * left(u)
        elbow = middle + radius * left(u + v) / (1 + u @ v)
        stop = end + 4.5 * v + radius * left(v)
        walls.extend([[*origin, *elbow], [*elbow, *stop]])
        caps[0].extend(origin)
        caps[1].extend(stop)
    worker = Worker(
        0 if batch_seed is None else seed,
        *(start + rng.uniform(-0.7, 0.7) * left(u)),
        angle=theta + rng.normal(0, 0.14),
    )
    # Worker.speed_scale belongs to the analytical controller. In these
    # single-body neural worlds the actuator gain is set by max_speed.
    speed = 42.0 * rng.uniform(0.82, 1.18)
    world = World(
        [worker],
        walls=walls + (caps[:1] if open_end else caps),
        feeders=[Feeder(0, *end, concentration=rng.uniform(0.7, 1.3))],
        nest=Nest(*start, radius=2, capacity=2),
        physics=dict(
            **PHYSICS,
            width=90,
            height=90,
            max_speed=speed,
            mark_rate=0,
            seed=seed if batch_seed is None else batch_seed,
        ),
    )
    paths = [(start, middle), (middle, end)]
    if gap:
        half = rng.uniform(2, 4)
        paths[:1] = [(start, start + (a / 2 - half) * u), (middle - (a / 2 - half) * u, middle)]
    strokes = [
        dict(
            tick=0,
            kind="stroke",
            start=x.tolist(),
            end=y.tolist(),
            mass=float(2 * np.linalg.norm(y - x)),
            label="Initial trail",
        )
        for x, y in paths
    ]
    return world, strokes


def trial(seed, index):
    bend = (1 if index % 4 < 2 else -1) if index % 2 else 0
    gap = bool((index // 4) % 2)
    open_end = bool((index // 8) % 2)
    w, strokes = corridor(seed, bend, gap, batch_seed=seed - index, open_end=open_end)
    return w, strokes, dict(seed=seed, bend=bend, gap=gap, open_end=open_end)


def demonstration():
    w, strokes = corridor(97012, 1, True, open_end=True)
    return make_scenario(
        "The return trip",
        w,
        STEPS,
        description="A single MaleCNS worker leaves the nest, crosses a gap in a trail and encounters food. Follow the crop and inspect the compass during the turn home.",
        controller=dict(kind="neural", graph="male", adapter=ADAPTER),
        interventions=strokes,
        stride=5,
        field_stride=100,
    )
