"""Quantitative checks of distance, time, signal and counting units for Phase 2."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from colony.protocols import write_json
from colony.world import ACT, F, Feeder, Worker, World
from colony.world.model import WORLD_MODEL


def action(n=1, **values):
    a = np.zeros((n, len(ACT)))
    for key, v in values.items():
        a[:, ACT.index(key)] = v
    return a


def motion():
    def follow(dt):
        w = World([Worker(5, 60, 40)], physics=dict(dt=dt))
        for _ in range(round(2 / dt)):
            w.step(action(thrust=0.42, turn=0.15))
        return w.state()[0, 1:3]

    coarse, regular, fine = [follow(step) for step in (0.02, 0.01, 0.005)]
    e1, e2 = [float(np.linalg.norm(x - fine)) for x in (coarse, regular)]
    if not (e2 < 0.3 and e2 <= e1 + 1e-8):
        raise AssertionError("Prescribed endpoint convergence")
    return dict(
        duration_s=2,
        dt_s=[0.02, 0.01, 0.005],
        endpoints_mm=[x.tolist() for x in (coarse, regular, fine)],
        coarse_error_mm=e1,
        nominal_error_mm=e2,
    )


def resolution(dx, diffusion):
    w = World(
        [Worker(0, 4, 8)],
        physics=dict(cell=dx, diffusion=diffusion, dt=0.1, width=32, height=16, half_life=0),
        walls=[[16, 0, 16, 16]],
    )
    w.intervene("stroke", start=[3, 8.25], end=[13, 8.25], mass=10)

    def sample():
        field = w.field()
        x, y = np.meshgrid(
            (np.arange(field.shape[1]) + 0.5) * dx, (np.arange(field.shape[0]) + 0.5) * dx
        )
        amount = field.sum() * dx**2
        centroid = np.array([(field * q).sum() / field.sum() for q in (x, y)])
        leak = field[:, round(16 / dx) :].sum() * dx**2
        if leak or field.min() < 0 or not math.isclose(amount, 10, abs_tol=1e-9, rel_tol=1e-8):
            raise AssertionError("Signal leaked, became negative or changed mass")
        return dict(
            mass=float(amount),
            centroid_mm=centroid.tolist(),
            blocked_side_mass=float(leak),
            midpoint=w.concentration(8, 8.25),
            probes=w.observe()[0, :2].tolist(),
        )

    before = sample()
    np.testing.assert_allclose(before["centroid_mm"], [8, 8.25], rtol=0, atol=1e-9)
    for _ in range(50):
        w.step(action())
    return dict(dx_mm=dx, diffusivity_mm2_s=diffusion, initial=before, after_5s=sample())


def lifetime(half_life):
    w = World(
        [Worker(0, 3, 3)], physics=dict(width=10, height=10, half_life=half_life, mark_rate=0)
    )
    w.intervene("stroke", start=[2, 2], end=[8, 8], mass=14)
    w.comparison(180000, stride=0, events=False)
    initial = 14
    expected = initial * (2 ** (-1800 / half_life) if half_life else 1.0)
    measured = float(w.field().sum())
    if not math.isclose(measured, expected, rel_tol=1e-8, abs_tol=1e-9):
        raise AssertionError("Decay clock mismatch")
    return dict(
        half_life_s=half_life or None,
        elapsed_s=1800,
        expected=expected,
        observed=measured,
        evaporated=w.ledger()["evaporated"],
    )


def marking(dt, per_distance):
    # Straight independent sweeps use matched speed and travel. At most one
    # event per exposure, so finite-step expectations use 1-exp(-lambda).
    n = 256
    bodies = [Worker(j, 4, 2 + 2 * j) for j in range(n)]
    rate = 0.1 if per_distance else 2.0
    w = World(
        bodies,
        physics=dict(
            width=96,
            height=2 * n + 4,
            dt=dt,
            max_speed=20,
            acceleration=2000,
            half_life=0,
            marks_per_mm=per_distance,
            mark_rate=rate,
            mark_mass=0.5,
            seed=31534,
        ),
    )
    u = action(n, mark=1, thrust=1)
    expected = variance = 0.0
    for _ in range(round(4 / dt)):
        f = w.step(u).frames[0]
        exposure = f[:, F.DISTANCE] if per_distance else np.full(n, dt)
        prob = -np.expm1(-rate * exposure)
        expected += float(prob.sum())
        variance += float(np.sum(prob * (1 - prob)))
    actual = w.ledger()["deposited"] / 0.5
    error = (actual - expected) / math.sqrt(variance)
    if abs(error) > 5:
        raise AssertionError("Marking event probability")
    return dict(
        dt_s=dt,
        workers=n,
        seconds=4,
        units="per mm" if per_distance else "per second",
        rate=rate,
        expected=expected,
        observed=actual,
        standardized_error=error,
    )


def lottery(trials=1200):
    bodies = [
        Worker(i, 5 + 1.5 * math.cos(i * math.pi / 2), 5 + 1.5 * math.sin(i * math.pi / 2))
        for i in range(4)
    ]
    counts = np.zeros(4, dtype=int)
    u = action(4, drink=1)
    for seed in range(1000, 1000 + trials):
        w = World(
            bodies if seed % 2 else bodies[::-1],
            physics=dict(width=10, height=10, seed=seed),
            feeders=[Feeder(1, 5, 5, slots=1)],
        )
        frame = w.step(u).frames[0]
        winners = frame[:, F.INTAKE] > 0
        if winners.sum() != 1 or frame[:, F.WAITING].sum() != 3:
            raise AssertionError("Slot allocation incorrect")
        counts += winners
    maximum = float(np.max(abs(counts - trials / 4) / math.sqrt(trials * 0.25 * 0.75)))
    if maximum > 5:
        raise AssertionError("Persistent first-claim bias")
    return dict(seeds=trials, claims=4, slots=1, accepted_by_id=counts.tolist(), max_abs_z=maximum)


def run():
    return dict(
        model=WORLD_MODEL,
        motion=motion(),
        fields=[resolution(dx, d) for dx in (0.5, 1.0, 2.0) for d in (0.0, 6.0)],
        decay=[lifetime(h) for h in (0, 900, 1800, 3600)],
        deposition=[marking(dt, mode) for mode in (False, True) for dt in (0.02, 0.01, 0.005)],
        slot_lottery=lottery(),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    opt = cli.parse_args()
    write_json(opt.out, run())
