"""Typed public interface to the native fixed-step world.

Angles are in radians, positive counterclockwise. +y is up. Worker rows are
ordered by increasing immutable worker ID. Only observe() crosses the boundary
into the controller, all other views are for experimenters.
"""

from __future__ import annotations

import hashlib
import json
import operator
import os
from dataclasses import asdict, dataclass
from enum import IntEnum
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import numpy as np

from ..brain import native
from ..graphs import digest

WORLD_MODEL = "disk-surface-v2"
SCHEMA = 1
SENSE = (
    "trail_l",
    "trail_r",
    "wall_l",
    "wall_r",
    "side_l",
    "side_r",
    "peer_l",
    "peer_r",
    "food",
    "taste",
    "nest",
    "stretch",
    "self_speed",
    "self_yaw",
    "previous_intake",
    "previous_exchange",
)
ACT = ("thrust", "turn", "drink", "release", "accept", "mark")
STATE = (
    "worker",
    "x",
    "y",
    "angle",
    "volume",
    "sugar",
    "motor",
    "speed",
    "yaw",
    "intake",
    "exchange",
    "feeding",
    "last_food",
)
FRAME = (
    "tick",
    "worker",
    "x",
    "y",
    "angle",
    "speed",
    "yaw",
    "volume",
    "sugar",
    "intake",
    "exchange",
    "distance",
    "deposit",
    "wall",
    "collision",
    "waiting",
    *SENSE,
    *ACT,
)
EVENT = ("tick", "kind", "worker", "other", "volume", "sugar", "signal", "x0", "y0", "x1", "y1")
KINDS = (
    "contact",
    "wall",
    "arrival",
    "drink",
    "queue",
    "transfer",
    "store",
    "refill",
    "deposit",
    "consume",
    "replace",
    "discard",
    "erase",
    "stroke",
    "rotate",
    "chemical",
    "supply",
)
Sense = IntEnum("Sense", {name.upper(): i for i, name in enumerate(SENSE)})
Act = IntEnum("Act", {name.upper(): i for i, name in enumerate(ACT)})
F = IntEnum("F", {name.upper(): i for i, name in enumerate(FRAME)})
Kind = IntEnum("Kind", {name.upper(): i for i, name in enumerate(KINDS)})
E = IntEnum("E", {name.upper(): i for i, name in enumerate(EVENT)})


def json_bytes(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def fingerprint(data):
    return hashlib.sha256(json_bytes(data)).hexdigest()


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_checkpoint(path, meta, arrays):
    """Atomic pickle-free archive. Hash metadata, shape, dtype and every array."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = {k: [a.dtype.str, list(a.shape), digest(a)] for k, a in arrays.items()}
    packet = {"version": SCHEMA, "meta": meta, "arrays": spec}
    packet["sha256"] = fingerprint(packet)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            np.savez(f, header=json_bytes(packet).decode(), **arrays)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def read_checkpoint(path):
    with np.load(path, allow_pickle=False) as f:
        packet = json.loads(str(f["header"]))
        sha = packet.pop("sha256")
        if packet["version"] != SCHEMA or sha != fingerprint(packet):
            raise ValueError("Invalid checkpoint header")
        if set(f.files) != {"header", *packet["arrays"]}:
            raise ValueError("Checkpoint array list changed")
        arrays = {}
        for name, spec in packet["arrays"].items():
            a = f[name]
            if [a.dtype.str, list(a.shape), digest(a)] != spec:
                raise ValueError(f"Checkpoint array mismatch for {name}")
            arrays[name] = a
        return packet["meta"], arrays


def quantity(volume, concentration):
    if not 0 <= volume <= 1e9 or not 0 <= concentration <= 100:
        raise ValueError("Invalid solution volume or concentration")
    return volume, volume * concentration


def identifier(value):
    if isinstance(value, bool) or not 0 <= operator.index(value) < 2**31:
        raise ValueError("Expected a nonnegative integer ID")
    return int(value)


@dataclass(frozen=True)
class Worker:
    id: int
    x: float
    y: float
    angle: float = 0.0
    capacity: float = 0.3
    intake_scale: float = 1.0
    volume: float = 0.0
    concentration: float = 0.0
    speed_scale: float = 1.0
    turn_scale: float = 1.0
    reflection: int = 1

    def row(self):
        return [
            identifier(self.id),
            self.x,
            self.y,
            self.angle,
            self.capacity,
            self.intake_scale,
            *quantity(self.volume, self.concentration),
            self.speed_scale,
            self.turn_scale,
            self.reflection,
        ]


@dataclass(frozen=True)
class Feeder:
    id: int
    x: float
    y: float
    radius: float = 2.0
    slots: int = 1
    volume: float = 1.0
    concentration: float = 1.0
    refill: bool = False

    def row(self):
        if not isinstance(self.refill, bool):
            raise ValueError("refill must be a boolean")
        return [
            identifier(self.id),
            self.x,
            self.y,
            self.radius,
            identifier(self.slots),
            *quantity(self.volume, self.concentration),
            int(self.refill),
        ]


@dataclass(frozen=True)
class Nest:
    x: float = 0.0
    y: float = 0.0
    radius: float = 0.0
    capacity: float = 0.0
    volume: float = 0.0
    concentration: float = 0.0

    def row(self):
        return [
            self.x,
            self.y,
            self.radius,
            self.capacity,
            *quantity(self.volume, self.concentration),
        ]


class Batch(NamedTuple):
    frames: np.ndarray
    events: np.ndarray


def defaults():
    return native().world_defaults()


def _normalized(defaults, overrides):
    options = defaults.copy()
    for name, value in (overrides or {}).items():
        if name not in defaults:
            raise ValueError(f"Unknown option {name}")
        expected = type(defaults[name])
        if expected is bool and type(value) is not bool:
            raise ValueError(f"{name} must be a boolean")
        if expected is int:
            value = operator.index(value)
        if expected is float and (isinstance(value, bool) or not np.isfinite(value)):
            raise ValueError(f"{name} must be finite")
        options[name] = expected(value)
    return options


class World:
    """One local arena. The analytical and external control paths are exclusive per tick."""

    def __init__(
        self,
        workers,
        *,
        physics=None,
        walls=(),
        feeders=(),
        nest=None,
        background=0.0,
        baseline=None,
    ):
        cfg, tuning = defaults()
        self.physics = _normalized(cfg, physics)
        self.baseline = _normalized(tuning, baseline)
        self.workers = tuple(
            sorted(
                (w if isinstance(w, Worker) else Worker(**w) for w in workers), key=lambda w: w.id
            )
        )
        self.feeders = tuple(
            sorted(
                (s if isinstance(s, Feeder) else Feeder(**s) for s in feeders), key=lambda s: s.id
            )
        )
        self.nest = nest if isinstance(nest, Nest) else Nest(**(nest or {}))
        self.walls = tuple(tuple(map(float, row)) for row in walls)
        self.background = float(background)
        self._native = native().World(
            self.physics,
            self.baseline,
            self.walls,
            [w.row() for w in self.workers],
            [f.row() for f in self.feeders],
            self.nest.row(),
            self.background,
        )
        self.n = len(self.workers)
        self.dt = self.physics["dt"]
        self.id = fingerprint(self.spec())

    def spec(self):
        return {
            "model": WORLD_MODEL,
            "physics": dict(self.physics),
            "baseline": dict(self.baseline),
            "workers": [asdict(w) for w in self.workers],
            "feeders": [asdict(s) for s in self.feeders],
            "nest": asdict(self.nest),
            "walls": [list(w) for w in self.walls],
            "background": self.background,
        }

    @property
    def ticks(self):
        return self._native.ticks

    def observe(self):
        return self._native.observe()

    def state(self):
        return self._native.state()

    def step(self, actions, *, sample=True, events=True):
        """Apply one [worker, actuator] array with all decisions already made."""
        actions = np.require(actions, dtype=np.float64, requirements=["C", "A"])
        return Batch(*self._native.step(actions, sample, events))

    def comparison(self, steps=1, *, stride=1, events=True):
        """Run the analytical control in native code. A zero stride omits pose samples."""
        steps, stride = map(operator.index, (steps, stride))
        if not (1 <= steps < 2**31 - 1 and 0 <= stride < 2**31):
            raise ValueError("Invalid step count or stride")
        return Batch(*self._native.comparison(steps, stride, events))

    def ledger(self, verify=True):
        """Liquid values are [microlitres, micromoles], signal in model mass units."""
        return self._native.ledger(verify)

    def field(self):
        return self._native.field()

    def concentration(self, x, y):
        return self._native.concentration(x, y)

    def intervene(self, kind, **args):
        """Experimenter-only changes committed at the current sensing boundary."""
        target = -1
        if kind == "stroke":
            x0, y0 = args.pop("start")
            x1, y1 = args.pop("end")
            data = [x0, y0, x1, y1, args.pop("mass")]
        elif kind == "clear":
            data = []
        elif kind == "chemical":
            enabled = args.pop("enabled")
            if type(enabled) is not bool:
                raise ValueError("Expected a boolean switch")
            data = [int(enabled)]
        elif kind == "rotate":
            target = identifier(args.pop("worker"))
            data = [args.pop("radians")]
        elif kind == "consume":
            data = [args.pop("volume")]
        elif kind in ("refill", "replace"):
            target = identifier(args.pop("source"))
            data = list(quantity(args.pop("volume"), args.pop("concentration")))
        else:
            raise ValueError(f"Unknown intervention {kind}")
        if args:
            raise ValueError(f"Unknown intervention fields {list(args)}")
        return self._native.intervene(kind, target, data + [0.0] * (5 - len(data)))

    def snapshot(self):
        d = self._native.snapshot()
        return dict(world_id=self.id, **d)

    def restore(self, data):
        if data.get("world_id") != self.id:
            raise ValueError("Checkpoint requires the same arena, IDs, seed and parameters")
        self._native.restore(data)

    def save(self, path):
        meta = self.snapshot()
        arrays = {k: meta.pop(k) for k in ("mass", "times")}
        write_checkpoint(path, meta, arrays)

    def load(self, path):
        meta, arrays = read_checkpoint(path)
        self.restore({**meta, **arrays})
