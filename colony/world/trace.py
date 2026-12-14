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
        interpretation="The delayed drives enter a recurrent graph. The terms decompose the readout, not the cause of each neuron's rate.",
    )
    return output
