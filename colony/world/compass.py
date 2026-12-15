"""Private cellular traces and compartment modulation for the MaleCNS graph.

No world object, pose, food location, route, or scoring signal enters this module.
Rows in the original matrix remain intact. Extra drives are explicitly recorded.
"""

from __future__ import annotations

import re

import numpy as np

from ..graphs import ROOT
from .model import SENSE, Sense
from .neural import CHANNELS, Neural, Ports

ADAPTER = "male-compass-v2"
CALIBRATION = ROOT / "scenarios" / "readouts" / "compass.json"
CIRCUITS = ("yaw", "compass", "travel", "goal", "coincidence")
READ = ("DNa02", "MN9", "DM1_lPN", "GNG301", "GNG215", "GNG359", "DM2_lPN", "l2LN23", "PFL3")
WATCH = (
    "EPG",
    "Delta7",
    "PEN_a(PEN1)",
    "PEN_b(PEN2)",
    "PEG",
    "PFNd",
    "PFNv",
    "hDeltaB",
    "FC2A",
    "FC2B",
)


def basis(angles):
    return np.column_stack((np.cos(angles), np.sin(angles)))


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def private_product(x, weights):
    """Keep the same reduction order at every worker index, even in odd batches.

    The small adapter projections use a batch of single-row products. A
    matrix-wide BLAS call may handle the last few workers with a different
    accumulation order. The full connectome still runs in a single batch.
    """
    rows = np.ascontiguousarray(x, dtype=np.float64)
    return (rows[:, None, :] @ weights)[:, 0]


def projection(w, targets, sources):
    """Preserve signed relative counts within a dendritic input compartment."""
    sub = w[targets][:, sources].toarray().astype(float)
    return (sub / np.maximum(1e-12, abs(sub).sum(axis=1, keepdims=True))).T


class CompassPorts(Ports):
    def __init__(self, graph):
        if graph.key != "male":
            raise ValueError("This compass requires MaleCNS compartment annotations")
        super().__init__(graph)
        a = graph.arrays
        rows = {k: graph.select(k) for k in (*READ, *WATCH)}
        self.probes = np.concatenate(list(rows.values()))
        self.nmotor = sum(len(rows[k]) for k in READ)
        self.groups = {}
        self.labels = []
        for name, ids in rows.items():
            self.groups[name] = slice(len(self.labels), len(self.labels) + len(ids))
            for i in ids:
                label = str(a["label"][i])
                if len(ids) != 2:
                    label += "#" + str(a["ids"][i])
                self.labels.append(label)
        self.fc = np.concatenate([rows["FC2A"], rows["FC2B"]])
        self.fc_slice = slice(self.groups["FC2A"].start, self.groups["FC2B"].stop)
        extra = np.concatenate([rows["EPG"], self.fc, rows["PFL3"]])
        self.inputs = np.concatenate([self.inputs, extra])
        self.index = np.concatenate([self.index, np.arange(len(extra)) + len(CHANNELS)])
        self.channels = (*CHANNELS, *("mod_" + str(a["ids"][i]) for i in extra))
        # PB glomeruli are 45 degrees apart on each side, interleaved by
        # half a glomerulus. Equalize wedge contributions across duplicate cells.
        pb = []
        for label in a["label"][rows["EPG"]]:
            side, index = re.fullmatch(r"EPG\(PB08\)_([LR])([1-8])", label).groups()
            pb.append((1 if side == "R" else -1) * (int(index) - 0.75))
        phases, inv, counts = np.unique(pb, return_inverse=True, return_counts=True)
        if len(phases) != 16 or len(pb) != 46:
            raise ValueError("Incomplete EPG map")
        self.wedges = basis(np.asarray(pb) * np.pi / 4)
        self.decode = self.wedges / (8 * counts[inv, None])
        columns = [int(re.search("_C([1-9])_", label)[1]) for label in a["label"][self.fc]]
        self.columns = basis((1 - np.asarray(columns)) * np.pi / 4)
        w = graph.matrix()
        self.bridge = projection(w, rows["PFL3"], rows["EPG"])
        self.fan = projection(w, rows["PFL3"], self.fc)

    def coincidence(self, previous):
        """A bounded gain on coactivation of the two measured PFL3 input arbors."""
        heading = private_product(previous[:, self.groups["EPG"]], self.bridge)
        goal = private_product(previous[:, self.fc_slice], self.fan)
        return 0.95 * heading * goal

    def manifest(self):
        return dict(
            **super().manifest(),
            wedge_basis=self.wedges.tolist(),
            fc_basis=self.columns.tolist(),
            receptor_count=len(CHANNELS),
            circuits=list(CIRCUITS),
            modulation="EPG persistence, FC2 travel traces and PFL3 input coincidence",
        )


class Compass(Neural):
    registry = CompassPorts
    adapter = ADAPTER

    def __init__(self, graph, ids, dt, *, noise=0.055, calibration=CALIBRATION, **kwargs):
        if dt != 0.01:
            raise ValueError("Compass calibration requires 100 Hz")
        super().__init__(graph, ids, dt, noise=noise, calibration=calibration, **kwargs)
        p = self.ports
        self.travel_map = np.asarray(self.calibration["travel_map"], float)
        self.gut = np.asarray(self.calibration["gut"], float)
        if (
            self.travel_map.shape != (len(self.graph.select("hDeltaB")), len(p.fc))
            or self.gut.shape != (len(self.graph.select("GNG359")),)
            or not np.isfinite(self.travel_map).all()
            or not np.isfinite(self.gut).all()
        ):
            raise ValueError("Invalid compass calibration")
        self._switch = np.ones(len(CIRCUITS))
        self._previous = np.zeros((self.n, len(p.probes)), np.float32)
        self._load = np.zeros(self.n)
        self._pressure = np.zeros(self.n)
        # A common arbitrary initial phase. No relation to the starting posture.
        self._trace = np.tile(p.wedges[:, 0], (self.n, 1))
        self._distance = np.zeros((self.n, self.travel_map.shape[0]))
        self._decay = np.exp(-dt / 900)
        self._slow = dict(
            compass_trace=self._trace,
            distance=self._distance,
            preceding=self._previous,
            circuit_mask=self._switch,
            stretch_history=self._load,
            pressure=self._pressure,
        )

    def intervene(self, kind, *, enabled, channels=None):
        if kind != "circuit":
            return super().intervene(kind, enabled=enabled, channels=channels)
        names = CIRCUITS if channels is None else channels
        if type(enabled) is not bool or not names or not set(names) <= set(CIRCUITS):
            raise ValueError("Invalid circuit intervention")
        self._switch[[CIRCUITS.index(k) for k in names]] = enabled

    def _compass(self, yaw, landmark):
        p = self.ports
        # Rotate the first harmonic of the 46 private slow activities by
        # proprioceptive yaw. Weak recurrent feedback anchors them to the cells.
        h = private_product(self._trace + 0.00015 * self._previous[:, p.groups["EPG"]], p.decode)
        c, s = np.cos(yaw), np.sin(yaw)
        h = np.column_stack((c * h[:, 0] - s * h[:, 1], s * h[:, 0] + c * h[:, 1]))
        if landmark is not None:
            # Egocentric bearing of a distant fixed light. Never a home beacon.
            if landmark.shape != (self.n,) or not np.isfinite(landmark).all():
                raise ValueError("Expected a finite bearing per worker")
            h += 0.065 * basis(-landmark)
        self._trace[:] = private_product(normalized(h), p.wedges.T)
        return 0.95 * self._trace

    def advance(self, observations, *, landmark=None):
        if observations.shape != (self.n, len(SENSE)) or not np.isfinite(observations).all():
            raise ValueError("Invalid local observation matrix")
        p, prev = self.ports, self._previous
        yaw_on, epg_on, travel_on, goal_on, coincidence_on = self._switch
        x = self.encode(observations, self.brain.ticks)
        epg = self._compass(observations[:, Sense.SELF_YAW] * (yaw_on * self.dt), landmark)
        # Integrate activity of measured hDeltaB cells with scalar optic flow.
        # Neither the orientation nor the coordinates of the body are supplied.
        flow = np.maximum(0.0, observations[:, Sense.SELF_SPEED]) * self.dt
        self._distance *= self._decay
        self._distance += flow[:, None] * prev[:, p.groups["hDeltaB"]]
        self._distance *= travel_on
        self._distance *= 1 - 0.15 * x[:, 6:7]
        # Graded satiety modulation. The early taste response wanes as
        # stretch projections saturate. No phase/role flag or timed reversal.
        stretch = private_product(prev[:, p.groups["GNG359"]], self.gut)
        full = 0.5 + 0.5 * np.tanh(32 * (stretch - 0.85))
        # A slow stretch response keeps the nest receptor sensitive through
        # the last part of unloading.
        self._load += (stretch - self._load) * 0.01
        loaded = np.clip(5 * self._load, 0, 1)
        x[:, 4] *= 1 - full
        x[:, 6] *= loaded
        x[:, :2] *= 1 - 0.93 * full[:, None]
        # Sustained bilateral pressure and low optic flow increase the gain
        # of spontaneous fluctuations. No escape direction is specified.
        pressure = np.minimum(x[:, 2], x[:, 3]) / (1 + (flow / 0.025) ** 2)
        self._pressure += 0.04 * (pressure - self._pressure)
        tone = x[:, 7:9]
        tone += 25 * self._pressure[:, None] * (tone - 0.5)
        np.clip(tone, 0, 1, out=tone)
        # The mapping is fitted to synthetic stationary tuning curves. The
        # trace and column basis determine the phase, including in darkness.
        fc = private_product(self._distance, self.travel_map)
        fc /= np.sqrt(12 + np.mean(fc * fc, axis=1, keepdims=True))
        fc *= 0.85 * goal_on * full[:, None]
        gain = p.coincidence(prev) * coincidence_on
        drives = np.column_stack((x, epg * epg_on, fc, gain)).astype(np.float32)
        y = self.brain.step(p.expand(drives)).T
        self._previous[:] = y
        z = private_product(y[:, : p.nmotor] * self._read_mask, self.coefficients)
        return np.clip(z, self._lower, 1.0), drives, y, z

    def snapshot(self):
        meta, arrays = super().snapshot()
        arrays.update({k: v.copy() for k, v in self._slow.items()})
        return meta, arrays

    def restore(self, meta, arrays):
        for k, dest in self._slow.items():
            a = arrays[k]
            if a.shape != dest.shape or a.dtype != dest.dtype or not np.isfinite(a).all():
                raise ValueError(f"Bad compass state {k}")
        if not np.isin(arrays["circuit_mask"], [0, 1]).all():
            raise ValueError("Bad circuit mask")
        super().restore(meta, arrays)
        for k, dest in self._slow.items():
            dest[:] = arrays[k]
