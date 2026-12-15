"""Verify resumption through a meal and isolate the effect of internal drives."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from colony.protocols import write_json
from colony.world.archive import inspect, record
from colony.world.model import F
from colony.world.runner import Experiment
from experiments.world_audit import audit


def continuation(path, spec, manifest):
    t = manifest["checkpoint_tick"]
    restored = Experiment(spec, backend=manifest["engine"]["backend"])
    restored.load(path / "middle.npz")
    if t != restored.ticks or not 0 < restored.world.state()[0, 4] < 0.3:
        raise ValueError("Expected the checkpoint during the meal")
    result = {}
    with TemporaryDirectory() as tmp:
        resumed = Path(tmp) / "resumed"
        m = record(restored, resumed, profile=False)
        for key in ("ledger", "final"):
            if m[key] != manifest[key]:
                raise ValueError(f"Different {key} after resume")
        for table in ("frames", "events", "probes", "fields"):
            file = table + ".parquet"
            # This example has no intervention on the checkpoint boundary.
            omitted = ["run", "event_id"] if table == "events" else ["run"]
            a = pq.read_table(path / file, filters=[("tick", ">", t)]).drop(omitted)
            b = pq.read_table(resumed / file).drop(omitted)
            if not a.equals(b):
                raise ValueError(f"Different {table} after resume")
            result[table] = len(a)
    return dict(resumed_from=t, through=m["stop"], equal_rows=result)


def cuts(path, spec, manifest):
    """Apply one selective perturbation at the same in-meal checkpoint."""
    net = Experiment(spec, backend=manifest["engine"]["backend"])
    summaries = {}
    stop = 7600
    for target in ("intact", "travel", "goal", "coincidence", "compass"):
        net.load(path / "middle.npz")
        if target != "intact":
            net.neural.intervene("circuit", enabled=False, channels=[target])
        block = net.advance(stop - net.ticks, fields=False)
        f = block.frames[:, 0]
        if target == "intact":
            original = pq.read_table(
                path / "frames.parquet", filters=[("tick", ">", block.start), ("tick", "<=", stop)]
            )
            for j in (F.X, F.Y, F.ANGLE, F.SUGAR, F.VOLUME, F.TURN):
                np.testing.assert_array_equal(f[:, j], original[j.name.lower()].to_numpy())
        last = f[f[:, F.FOOD] == 1]
        leaving = np.flatnonzero(f[:, F.FOOD] == 0)
        first = int(leaving[0]) if len(leaving) else None
        summaries[target] = dict(
            first_sample_away=int(f[first, F.TICK]) if first is not None else None,
            turn_peak_at_food=float(np.max(abs(last[:, F.TURN]))),
            angle_change_before_leaving_deg=float(
                np.rad2deg(
                    np.angle(
                        np.exp(
                            1j * (f[first if first is not None else -1, F.ANGLE] - f[0, F.ANGLE])
                        )
                    )
                )
            ),
            stored=net.world.ledger()["stored"],
        )
    return dict(through=stop, treatments=summaries)


def run(folder):
    m, spec = inspect(folder)
    return dict(
        run=m["run"],
        audit=audit(folder),
        continuation=continuation(folder, spec, m),
        perturbations=cuts(folder, spec, m),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    opt = cli.parse_args()
    write_json(opt.out, run(opt.folder))
