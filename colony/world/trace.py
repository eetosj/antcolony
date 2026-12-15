"""Audit one recorded decision from typed observations, receptor drives and probes."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .archive import inspect
from .model import ACT, SENSE


def row_at(path, tick, worker):
    table = pq.read_table(path, filters=[("tick", "=", tick), ("worker", "=", worker)])
    if len(table) != 1:
        raise ValueError(f"No unique recorded sample for worker {worker} at tick {tick}")
    return table.to_pylist()[0]


def compass_sample(ports, sample):
    """Project the archived population and internal drives onto their angular bases."""
    drives = dict(zip(ports["channels"], sample["input"], strict=True))

    def phase(cells, basis, *, internal=False):
        readings = [
            drives["mod_" + cell["id"]] if internal else rate
            for cell, rate in zip(ports["probes"], sample["activity"], strict=True)
            if cell["cell"] in cells
        ]
        # A PB wedge can contain two, three or four cells. Weight each wedge
        # equally and collapse the coincident first and last FC2 columns.
        directions, groups = np.unique(np.round(basis, 12), axis=0, return_inverse=True)
        means = np.bincount(groups, weights=readings) / np.bincount(groups)
        vector = 2 * means @ directions / len(directions)
        amplitude = math.hypot(*vector)
        return dict(
            cells=len(readings),
            amplitude=amplitude,
            degrees=math.degrees(math.atan2(vector[1], vector[0])) if amplitude > 0.05 else None,
        )

    return dict(
        epg=phase({"EPG"}, ports["wedge_basis"]),
        fc2_drive=phase({"FC2A", "FC2B"}, ports["fc_basis"], internal=True),
        reference="Private starting phase, positive counterclockwise",
    )


def trace(folder, tick, worker, action="turn"):
    """Read the actual decoder operands. This never evaluates a controller."""
    path = Path(folder)
    m, scenario = inspect(path)
    if action not in ACT:
        raise ValueError("Unknown action")
    f = row_at(path / "frames.parquet", tick, worker)
    output = dict(
        run=m["run"],
        worker=worker,
        tick=tick,
        time_s=tick * m["dt"],
        controller=m["engine"]["kind"],
        action=action,
        command=f[action],
        observations_before_step={k: f[k] for k in SENSE},
        state_after_step={
            k: f[k]
            for k in ("x", "y", "angle", "speed", "yaw", "volume", "sugar", "intake", "exchange")
        },
        actuators={k: f[k] for k in ACT},
    )
    engine = m["engine"]
    if engine["kind"] == "comparison":
        output["policy"] = scenario["world"]["baseline"]
        return output

    p = row_at(path / "probes.parquet", tick, worker)
    ports = engine["ports"]
    coefficients = np.array(engine["calibration"]["coefficients"])[:, ACT.index(action)]
    active = {r["label"]: True for r in ports["probes"][: len(coefficients)]}
    for change in scenario["interventions"]:
        # t is a boundary before the decision saved as t+1.
        if change["tick"] >= tick:
            break
        if change["kind"] == "motor":
            for k in change.get("channels", list(active)):
                active[k] = change["enabled"]
    contributions = []
    for cell, rate, weight in zip(
        ports["probes"][: len(active)], p["activity"][: len(active)], coefficients, strict=True
    ):
        enabled = active[cell["label"]]
        contributions.append(
            dict(
                **cell,
                rate=rate,
                gain=float(weight),
                enabled=enabled,
                contribution=float(rate * weight * enabled),
            )
        )
    raw = p["preclamp"][ACT.index(action)]
    total = math.fsum(r["contribution"] for r in contributions)
    expected = min(1.0, max(-1.0 if action == "turn" else 0.0, raw))
    if not math.isclose(total, raw, abs_tol=1e-10, rel_tol=1e-10) or f[action] != expected:
        raise ValueError("Recorded decoder operands and command disagree")
    output.update(
        graph=engine["graph"]["release"],
        model=engine["graph"]["model"],
        drive_from_boundary=tick - 1 - engine["delay"] if tick > engine["delay"] else None,
        inputs=[
            dict(
                channel=k, drive=v, cells=[cell for cell in ports["inputs"] if cell["channel"] == k]
            )
            for k, v in zip(ports["channels"], p["input"], strict=True)
        ],
        contributions=sorted(contributions, key=lambda c: -abs(c["contribution"])),
        preclamp=raw,
        reconstruction_error=total - raw,
        interpretation="The terms decompose the readout. Establishing causality requires paired interventions.",
    )
    if "wedge_basis" in ports:
        # Only the external receptor channels passed through the delay queue.
        n = ports["receptor_count"]
        output["compass"] = compass_sample(ports, p)
        output["internal_drives"] = output["inputs"][n:]
        output["inputs"] = output["inputs"][:n]
    return output
