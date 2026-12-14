"""Intervene on one worker mid-walk from a common reconstructed checkpoint."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from colony.protocols import write_json
from colony.world import F
from colony.world.runner import Experiment, load_scenario


def study(backend="cpu", threads=4):
    spec = load_scenario("corridor")
    spec.update(stride=1, steps=400, interventions=spec["interventions"][:1])
    start = 120
    stop = 200
    treatments = {
        "intact": [],
        "rotation": [dict(tick=start, kind="rotate", worker=0, radians=math.pi)],
        "no_chemical": [
            dict(tick=start, kind="chemical", enabled=False),
            dict(tick=stop, kind="chemical", enabled=True),
        ],
        "trail_input_cut": [
            dict(tick=start, kind="receptors", enabled=False, channels=["trail_l", "trail_r"]),
            dict(tick=stop, kind="receptors", enabled=True, channels=["trail_l", "trail_r"]),
        ],
        "motor_cut": [
            dict(tick=start, kind="motor", enabled=False),
            dict(tick=stop, kind="motor", enabled=True),
        ],
    }
    initial = Experiment(spec, backend=backend, threads=threads)
    head = initial.advance(start)
    if head.frames[-1, 0, F.SPEED] < 5:
        raise AssertionError("This comparison requires a moving worker")
    runs = {}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "common.npz"
        initial.save(path)
        for label, events in treatments.items():
            run = Experiment(
                {**spec, "interventions": [*spec["interventions"], *events]},
                backend=backend,
                threads=threads,
            )
            run.load(path, fork=True)
            data = run.advance(run.steps - start, fields=False)
            f = data.frames[:, 0, :]
            x, y, z = (data.neural[k][:, 0, :] for k in ("input", "activity", "preclamp"))
            if label == "intact":
                control = f.copy()
                drive = x.copy()
            if label == "motor_cut" and (
                np.any(z[: stop - start])
                or not np.any(y[: stop - start])
                or not np.any(z[stop - start :])
            ):
                raise AssertionError("Motor cut did not act before decoding")
            if label == "trail_input_cut" and (
                np.any(x[: stop - start, :2]) or not np.any(x[: stop - start, 7:])
            ):
                raise AssertionError("Incorrect selective receptor cut")

            def first(mask):
                at = np.flatnonzero(mask)
                return int(at[0]) + 1 if len(at) else None

            runs[label] = dict(
                interventions=events,
                first_changed_drive_step=first((x != drive).any(axis=1)),
                first_changed_turn_over_001_step=first(
                    abs(f[:, F.TURN] - control[:, F.TURN]) > 0.01
                ),
                net_forward_mm=float(f[stop - start - 1, F.X] - head.frames[-1, 0, F.X]),
                mean_speed_mm_s=float(f[: stop - start, F.SPEED].mean()),
                peak_abs_turn_difference=float(abs(f[:, F.TURN] - control[:, F.TURN]).max()),
                x_at_4s=float(f[-1, F.X]),
                samples=[
                    dict(
                        tick=int(f[j, F.TICK]),
                        x=float(f[j, F.X]),
                        speed=float(f[j, F.SPEED]),
                        sensed=f[j, F.TRAIL_L : F.TRAIL_R + 1].tolist(),
                        drives=x[j, :2].tolist(),
                        dna02_pair=y[j, 2:4].tolist(),
                        preclamp=z[j, :2].tolist(),
                        bounded=f[j, F.THRUST : F.TURN + 1].tolist(),
                    )
                    for j in (0, 1, 4, 9, 19, 49, 79, 80, 89, 139, 279)
                ],
            )
    if not runs["rotation"]["net_forward_mm"] < 0 < runs["intact"]["net_forward_mm"]:
        raise AssertionError("Body reversal failed")
    return dict(
        graph=initial.neural.graph.id,
        controller=initial.neural.identity,
        backend=backend,
        scenario=initial.id,
        worker=0,
        seed=spec["world"]["physics"]["seed"],
        change_at_boundary=start,
        reconnect_at_boundary=stop,
        initial_speed_mm_s=float(head.frames[-1, 0, F.SPEED]),
        runs=runs,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--output", type=Path, required=True)
    opt = cli.parse_args()
    write_json(opt.output, study(opt.backend))
