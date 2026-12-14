"""Arena construction and scoring gates. Coordinates never enter a policy."""

from __future__ import annotations

import math

import numpy as np

from .model import F, Feeder, Nest, Worker, World

FORK_CENTER = (40.0, 40.0)
FORK_WIDTH = 5.0
FORK_LENGTH = 29.0
FORK_GATE = 7.0
FORK_TYPES = {"asymmetric": (30, -120), "symmetric30": (30, -30), "symmetric60": (60, -60)}


def unit(angle):
    return np.array([math.cos(angle), math.sin(angle)])


def fork_geometry(kind="asymmetric", side=1, width=FORK_WIDTH, length=FORK_LENGTH):
    """Offset each ray and join adjacent boundaries at their intersection."""
    if side not in (-1, 1):
        raise ValueError("side is a reflection sign")
    rays = [math.radians(side * angle) for angle in FORK_TYPES[kind]] + [math.pi]
    origin = np.asarray(FORK_CENTER)
    radius = width / 2
    edges = []
    for angle in rays:
        u = unit(angle)
        left = np.array([-u[1], u[0]])
        end = origin + length * u
        cap = []
        for sign in (-1, 1):
            gap = min(((other - angle) * sign) % (2 * math.pi) for other in rays if other != angle)
            start = origin + u * radius / math.tan(0.5 * gap) + left * (sign * radius)
            stop = end + left * (sign * radius)
            if np.linalg.norm(start - origin) >= length:
                raise ValueError("Arms too short to fit junction")
            edges.append([*start, *stop])
            cap.extend(stop)
        edges.append(cap)
    return edges


def approach(seed, side=1, loaded=False, twin=False):
    """An egocentrically identical twin reverses handed noise for a strict mirror check."""
    rng = np.random.default_rng(seed)
    sign = side if twin else 1
    return Worker(
        0,
        FORK_CENTER[0] - 21.0,
        FORK_CENTER[1] + sign * rng.uniform(-1.65, 1.65),
        sign * float(rng.normal(0, 0.15)),
        speed_scale=float(np.exp(rng.normal(0, 0.225))),
        turn_scale=float(np.exp(rng.normal(0, 0.117))),
        reflection=sign,
        volume=0.25 if loaded else 0.0,
        concentration=1.0 if loaded else 0.0,
    )


def fork(
    seed,
    kind="asymmetric",
    side=1,
    loaded=False,
    marked=False,
    twin=False,
    baseline=None,
    physics=None,
):
    config = {
        **(physics or {}),
        "width": 80,
        "height": 80,
        "seed": seed,
        "half_life": 0,
        "mark_rate": 0,
        "chemical": True,
        "diffusion": 0,
    }
    return World(
        [approach(seed, side, loaded, twin)],
        physics=config,
        walls=fork_geometry(kind, side),
        background=1.0 if marked else 0.0,
        baseline=baseline,
    )


def corridor(seed, side=1, chemical=True, baseline=None, physics=None):
    """Identical arms and stocks. Only a narrow trail distinguishes one arm."""
    config = {
        **(physics or {}),
        "width": 80,
        "height": 80,
        "seed": seed,
        "half_life": 1800,
        "mark_rate": 0,
        "chemical": chemical,
        "diffusion": 0,
    }
    origin = np.asarray(FORK_CENTER)
    ends = [origin + 25 * unit(sign * math.pi / 6) for sign in [1, -1]]
    world = World(
        [approach(seed)],
        physics=config,
        walls=fork_geometry("symmetric30"),
        feeders=[Feeder(i, *xy) for i, xy in enumerate(ends)],
        nest=Nest(14, 40, 2, 5),
        baseline=baseline,
    )
    world.intervene("stroke", start=[13, 40], end=FORK_CENTER, mass=52.0)
    world.intervene("stroke", start=FORK_CENTER, end=ends[0 if side == 1 else 1], mass=50.0)
    return world


def score_fork(frames, kind="asymmetric", side=1):
    """Observer-only first exit. A failure is never silently reassigned."""
    local = frames[:, 0, [F.X, F.Y]] - np.asarray(FORK_CENTER)
    inside = np.flatnonzero((local[:, 0] > -FORK_GATE) & (np.abs(local[:, 1]) <= FORK_WIDTH / 2))
    if not len(inside):
        return "missed", None
    first = int(inside[0])
    x = local[first:]
    exits = []
    for j, deg in enumerate((*FORK_TYPES[kind], 180)):
        angle = math.radians(deg * side)
        u = unit(angle)
        v = np.array([-u[1], u[0]])
        beyond = np.flatnonzero(((x @ u) >= FORK_GATE) & (np.abs(x @ v) <= FORK_WIDTH / 2))
        if len(beyond):
            exits.append((first + int(beyond[0]), j))
    if not exits:
        return "timeout", None
    index, arm = min(exits)
    outcome = ("first", "second", "return")[arm]
    return outcome, int(frames[index, 0, F.TICK])
