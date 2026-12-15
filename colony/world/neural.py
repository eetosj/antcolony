"""An experimental local sensor and motor adapter for the measured fly graphs.

The alternative analytical policy is never called in this module. The only
route from the encoders to the actuators is through recorded neuron rows.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..brain import Brain
from ..graphs import MODEL, ROOT, Graph
from .model import ACT, SENSE, Sense, fingerprint

ADAPTER = "local-fly-v1"
CHANNELS = (
    "trail_l",
    "trail_r",
    "touch_l",
    "touch_r",
    "taste",
    "stretch",
    "nest",
    "tone_l",
    "tone_r",
)
DESCENDING = (
    "DNa01",
    "DNa02",
    "DNg13",
    "DNa03",
    "DNa05",
    "DNa06",
    "DNa07",
    "DNa08",
    "DNa09",
    "DNa10",
    "DNp01",
    "DNp02",
    "DNp04",
    "DNp09",
    "DNp13",
)
CALIBRATIONS = ROOT / "scenarios" / "readouts"


class Ports:
    """All mappings are explicit modeling hypotheses. Each worker gets its own columns."""

    channels = CHANNELS

    def __init__(self, graph):
        self.graph = graph
        specs = [
            ("ORN_DM1", "L"),
            ("ORN_DM1", "R"),
            ("JO-FV", "L"),
            ("JO-FV", "R"),
            ("LB3c", None),
            ("LB1a", None),
            ("ORN_DM2", None),
            ("ORN_V", "L"),
            ("ORN_V", "R"),
        ]
        groups = [graph.select(cell, side) for cell, side in specs]
        if not all(len(group) for group in groups):
            raise ValueError("Incomplete receptor registry")
        self.inputs = np.concatenate(groups)
        self.index = np.repeat(np.arange(len(groups)), list(map(len, groups)))
        self.motor = (*DESCENDING, "MN9" if graph.key == "male" else "CB0701")
        self.nmotor = 2 * len(self.motor)
        self.readings = [(cell, side) for cell in (*self.motor, "DM1_lPN") for side in ("L", "R")]
        rows = [graph.select(cell, side) for cell, side in self.readings]
        if not all(len(group) == 1 for group in rows):
            raise ValueError("Ambiguous probe registry")
        self.probes = np.concatenate(rows)
        self.labels = [f"{name}_{side}" for name, side in self.readings]

    def manifest(self):
        a = self.graph.arrays

        def row(i):
            return dict(
                row=int(i), id=str(a["ids"][i]), cell=str(a["cell"][i]), side=str(a["hemi"][i])
            )

        return dict(
            inputs=[
                dict(channel=self.channels[int(k)], **row(i))
                for k, i in zip(self.index, self.inputs, strict=True)
            ],
            probes=[
                dict(label=name, **row(i)) for name, i in zip(self.labels, self.probes, strict=True)
            ],
            channels=list(self.channels),
            outputs=list(ACT),
        )

    def expand(self, x):
        return np.ascontiguousarray(x.T[self.index], dtype=np.float32)


def calibration_path(key):
    return CALIBRATIONS / (key + ".json")


class Neural:
    """Causal adapter with an explicit input delay and private counter-based noise."""

    registry = Ports
    adapter = ADAPTER

    def __init__(
        self,
        graph,
        ids,
        dt,
        *,
        seed=1,
        backend="auto",
        threads=0,
        delay=1,
        noise=0.17,
        calibration=None,
    ):
        self.ids = tuple(map(int, ids))
        self.seed = int(seed)
        self.dt = float(dt)
        self.graph = graph if isinstance(graph, Graph) else Graph(graph)
        self.ports = self.registry(self.graph)
        self.n = len(self.ids)
        if len(set(self.ids)) != self.n or not 0 <= delay <= 1000 or int(delay) != delay:
            raise ValueError("Invalid worker identities or sensory delay")
        if not 0 <= noise <= 1 or not 0 < dt <= 1 or seed < 0:
            raise ValueError("Invalid noise or timing")
        self.noise = float(noise)
        self.delay = int(delay)
        path = Path(calibration) if calibration else calibration_path(self.graph.key)
        record = json.loads(path.read_text())
        self.calibration = record
        if (
            record.get("graph") != self.graph.id
            or record.get("model") != MODEL
            or record.get("adapter") != self.adapter
            or record.get("ports_sha256") != fingerprint(self.ports.manifest())
            or record.get("outputs") != list(ACT)
        ):
            raise ValueError("Readout does not match the model and recorded graph")
        self.coefficients = np.array(record["coefficients"], np.float64)
        if (
            self.coefficients.shape != (self.ports.nmotor, len(ACT))
            or not np.isfinite(self.coefficients).all()
        ):
            raise ValueError("Invalid actuator calibration")
        self.brain = Brain(
            self.graph,
            self.n,
            self.ports.inputs,
            self.ports.probes,
            backend=backend,
            threads=threads,
        )
        self._mask = np.ones(len(CHANNELS), np.float32)
        self._read_mask = np.ones(self.ports.nmotor, np.float64)
        self._queue = np.zeros((self.delay + 1, self.n, len(CHANNELS)), np.float32)
        self._turn = np.zeros(self.n, np.float64)
        self._current_block = -1
        self._samples = None
        self._rate = np.exp(-self.dt / 0.22)
        self._gain = np.sqrt(1 - self._rate**2)
        self._lower = np.asarray([0, -1, 0, 0, 0, 0], np.float64)
        self.identity = fingerprint(
            dict(
                adapter=self.adapter,
                graph=self.graph.id,
                coefs=fingerprint(record),
                ids=self.ids,
                seed=self.seed,
                dt=self.dt,
                delay=self.delay,
                noise=self.noise,
                backend=self.brain.info["backend"],
            )
        )

    def _innovations(self, t):
        block, offset = divmod(t, 1024)
        if block != self._current_block:
            # One independent stream per immutable worker ID and block. Counter
            # reconstruction makes checkpoint size independent of stream length.
            self._samples = np.stack(
                [
                    np.random.default_rng([self.seed, i, block, 3409]).standard_normal(1024)
                    for i in self.ids
                ],
                axis=1,
            )
            self._current_block = block
        return self._samples[offset]

    def encode(self, observations, t):
        """Map egocentric sensory columns to separate receptor groups."""
        x = self._queue[t % len(self._queue)]
        trail = observations[:, :2]
        x[:, :2] = trail / (0.45 + trail)
        x[:, 2:4] = np.minimum(
            1, observations[:, 2:4] + 0.55 * observations[:, 6:8] + 0.15 * observations[:, 4:6]
        )
        x[:, 4] = observations[:, Sense.FOOD] * (
            0.65 + 0.35 * np.minimum(1, observations[:, Sense.TASTE])
        )
        x[:, 5] = observations[:, Sense.STRETCH]
        x[:, 6] = observations[:, Sense.NEST]
        self._turn *= self._rate
        self._turn += self._gain * self._innovations(t)
        fluctuation = self.noise * np.tanh(self._turn)
        x[:, 7] = 0.5 + fluctuation
        x[:, 8] = 0.5 - fluctuation
        return np.clip(self._queue[(t - self.delay) % len(self._queue)], 0, 1) * self._mask

    def intervene(self, kind, *, enabled, channels=None):
        """A sensory cut acts at the receptor input, a motor cut before decoding."""
        if type(enabled) is not bool:
            raise ValueError("Expected boolean enabled")
        if kind == "receptors":
            names, mask = CHANNELS, self._mask
        elif kind == "motor":
            names, mask = self.ports.labels[: self.ports.nmotor], self._read_mask
        else:
            raise ValueError("Unknown neural intervention")
        chosen = names if channels is None else channels
        if not isinstance(chosen, (list, tuple)) or not chosen or not set(chosen) <= set(names):
            raise ValueError("Invalid intervention channels")
        mask[[names.index(k) for k in chosen]] = float(enabled)

    def advance(self, observations):
        """Return bounded commands, neural inputs, raw output rates and pre-clamp commands."""
        if observations.shape != (self.n, len(SENSE)) or not np.isfinite(observations).all():
            raise ValueError("Invalid local observation matrix")
        x = self.encode(observations, self.brain.ticks)
        y = self.brain.step(self.ports.expand(x)).T
        logits = (y[:, : self.ports.nmotor] * self._read_mask) @ self.coefficients
        actions = np.clip(logits, self._lower, 1.0)
        return actions, x, y, logits

    def snapshot(self):
        tick, state = self.brain.snapshot()
        return dict(identity=self.identity, tick=tick), dict(
            neural=state,
            delay=self._queue.copy(),
            wander=self._turn.copy(),
            receptor_mask=self._mask.copy(),
            motor_mask=self._read_mask.copy(),
        )

    def restore(self, meta, arrays):
        if meta["identity"] != self.identity:
            raise ValueError("Neural checkpoint identity mismatch")
        pairs = [
            (self._queue, "delay"),
            (self._turn, "wander"),
            (self._mask, "receptor_mask"),
            (self._read_mask, "motor_mask"),
        ]
        for dst, k in pairs:
            a = arrays[k]
            if a.shape != dst.shape or a.dtype != dst.dtype or not np.isfinite(a).all():
                raise ValueError(f"Bad neural state {k}")
            if k.endswith("mask") and not np.isin(a, [0.0, 1.0]).all():
                raise ValueError("Invalid neural mask")
        self.brain.restore(arrays["neural"], meta["tick"])
        for dst, k in pairs:
            dst[:] = arrays[k]
        self._current_block = -1
