"""Behavioral observers kept outside the simulator and blind comparison policy."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .arenas import fork, score_fork
from .model import F, Feeder, Worker, World

BANDS = {
    "speed_mm_s": (15.03121, 21.03841),
    "turn_deg": (19.43282, 23.44336),
    "drinking_s": (60.125, 81.25),
}


def quartiles(x):
    values = np.asarray(x, float)
    if not values.size:
        return {"n": 0}
    p25, med, p75 = np.percentile(values, [25, 50, 75])
    return {"n": len(values), "p25": float(p25), "median": float(med), "p75": float(p75)}


def bootstrap(values, seed):
    rng = np.random.default_rng(seed)
    values = np.array(values)
    medians = np.median(values[rng.integers(len(values), size=(2000, len(values)))], axis=1)
    return [float(x) for x in np.percentile(medians, [2.5, 97.5])]


def tracking_windows(xy, dt, reward):
    """Match the 30 Hz recording process using linear temporal interpolation."""
    t = np.arange(len(xy)) * dt
    clock = np.arange(int(t[-1] * 30 + 1e-8) + 1) / 30
    sampled = np.stack([np.interp(clock, t, col) for col in xy.T], axis=1)
    x, y = sampled.T
    valid = (
        (x > 5) & (x < 292) & (y > 5) & (y < 205) & (np.linalg.norm(sampled - reward, axis=1) > 10)
    )
    a = np.arange(0, len(sampled) - 12, 12)
    b = a + 12
    jumps = np.linalg.norm(np.diff(sampled, axis=0), axis=1) > 2
    bad = np.r_[0, np.cumsum(~valid)]
    bad_jump = np.r_[0, np.cumsum(jumps)]
    ok = (bad[b + 1] == bad[a]) & (bad_jump[b] == bad_jump[a])
    d = sampled[b] - sampled[a]
    speed = np.linalg.norm(d, axis=1) / 0.4
    moving = speed >= 10
    pair = moving[:-1] & moving[1:]
    angle = np.arctan2(d[:, 1], d[:, 0])
    turns = np.abs(np.rad2deg(np.angle(np.exp(1j * np.diff(angle)))))
    near = np.minimum.reduce((x, 297 - x, y, 210 - y)) <= 5
    boundary = np.r_[0, np.cumsum(near)]
    edge = boundary[b + 1] > boundary[a]
    return {
        "speed_mm_s": speed[ok],
        "turn_deg": turns[pair & ok[:-1] & ok[1:]],
        "unrestricted_mm_s": speed,
        "unrestricted_turn_deg": turns[pair],
        "edge_mm_s": speed[edge],
        "edge_turn_deg": turns[pair & edge[:-1] & edge[1:]],
    }


def tracking_worker(parameters, seed, visits=4, seconds=180):
    personal = np.random.default_rng(seed)
    speed, turn, drink = personal.normal(size=3)
    scatter = parameters.get("variation", {})
    speed = math.exp(speed * scatter.get("speed", 0.225))
    turn = math.exp(turn * scatter.get("turn", 0.117))
    drink = math.exp(drink * scatter.get("drink", 0.2))
    tune = parameters.get("baseline", {})
    cfg = parameters.get("physics", {})
    groups = {}
    for visit in range(visits):
        physics = {**cfg, "seed": seed * 16 + visit, "mark_rate": 0}
        reward = np.array([50.0 if visit % 2 == 0 else 247.0, 105.0])
        start = [148.5, 105.0]
        ant = Worker(
            0,
            *start,
            angle=float(personal.uniform(-np.pi, np.pi)),
            speed_scale=speed,
            turn_scale=turn,
            intake_scale=drink,
        )
        world = World([ant], physics={**physics, "width": 297, "height": 210}, baseline=tune)
        frames = world.comparison(round(seconds / world.dt), events=False).frames
        xy = np.vstack([start, frames[:, 0, [F.X, F.Y]]])
        windows = tracking_windows(xy, world.dt, reward)
        for key, values in windows.items():
            groups.setdefault(key, []).append(values)
        # Score continuous feeding while contact is maintained, conditionally on arrival.
        # The rate varies within and between workers. No duration is passed to the policy.
        b = Worker(0, 5.0, 5.0, intake_scale=drink * math.exp(personal.normal(0, 0.09)))
        assay = World(
            [b],
            feeders=[Feeder(1, 5.0, 5.0)],
            physics={**physics, "width": 12, "height": 12},
            baseline=tune,
        )
        trial = assay.comparison(round(180 / assay.dt), events=False).frames[:, 0, :]
        filled = np.flatnonzero(trial[:, F.VOLUME] >= b.capacity - 1e-9)
        if len(filled):
            end = int(filled[0]) + 1
            groups.setdefault("drinking_s", []).append(
                [float(np.count_nonzero(trial[:end, F.INTAKE])) * assay.dt]
            )
    report = {
        "seed": seed,
        "speed_scale": speed,
        "turn_scale": turn,
        "drink_scale": drink,
        "metrics": {},
    }
    for key, chunks in groups.items():
        values = np.concatenate(chunks)
        if len(values):
            report["metrics"][key] = {
                "n": len(values),
                "median": float(np.median(values)),
                "p95": float(np.percentile(values, 95)),
                "under_2": float((values < 2).mean()),
            }
    return report


def track_population(parameters, seed, count=46, visits=4, seconds=180):
    ants = [tracking_worker(parameters, seed + i, visits, seconds) for i in range(count)]
    stats = {}
    for name in sorted(set().union(*(row["metrics"] for row in ants))):
        values = [row["metrics"][name] for row in ants if name in row["metrics"]]
        med = [d["median"] for d in values]
        r = quartiles(med)
        r.update(
            total=sum(d["n"] for d in values),
            median_bootstrap95=bootstrap(med, seed),
            within_worker_p95=quartiles([d["p95"] for d in values]),
        )
        if name.endswith("_mm_s"):
            r["under_2_mm_s"] = quartiles([d["under_2"] for d in values])
        stats[name] = r
    checks = {}
    for name, (lo, hi) in BANDS.items():
        v = stats.get(name, {})
        checks[name] = v.get("n", 0) >= 40 and lo <= v["median"] <= hi and v["p75"] > v["p25"]
    return {
        "seed": seed,
        "workers": count,
        "visits_per_worker": visits,
        "motion_seconds_per_visit": seconds,
        "summary": stats,
        "workers_data": ants,
        "checks": checks,
        "pass": all(checks.values()),
    }


def wilson(successes, total):
    if not total:
        return None
    z = 1.95996398454
    p = successes / total
    center = p + z * z / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    divisor = 1 + z * z / total
    return [(center - spread) / divisor, (center + spread) / divisor]


def junction_trial(parameters, seed, kind, side, loaded, marked, *, twin=False):
    w = fork(
        seed,
        kind,
        side,
        loaded,
        marked,
        twin,
        parameters.get("baseline"),
        parameters.get("physics"),
    )
    frames = w.comparison(round(6 / w.dt), events=False).frames
    inputs = frames[:, :, [F.TRAIL_L, F.TRAIL_R]]
    if w.ledger(False)["deposited"] != 0 or not np.allclose(
        inputs, float(marked), rtol=0, atol=1e-10
    ):
        raise RuntimeError("The junction surface was not held uniform")
    arm, tick = score_fork(frames, kind, side)
    physical = None
    if arm in ("first", "second"):
        physical = "left" if (arm == "first") == (side == 1) else "right"
    return dict(seed=seed, side=side, loaded=loaded, arm=arm, physical=physical, tick=tick)


def choice_summary(rows):
    counts = Counter(r["arm"] for r in rows)
    decided = counts["first"] + counts["second"]
    left = sum(r["physical"] == "left" for r in rows)
    return {
        "trials": len(rows),
        "decided": decided,
        "completion": decided / len(rows),
        "first": counts["first"],
        "second": counts["second"],
        "return": counts["return"],
        "timeout": counts["timeout"],
        "missed": counts["missed"],
        "first_fraction": counts["first"] / decided if decided else None,
        "first_wilson95": wilson(counts["first"], decided),
        "left_fraction": left / decided if decided else None,
        "left_wilson95": wilson(left, decided),
        "decision_tick": quartiles([d["tick"] for d in rows if d["physical"]]),
    }


def junction_population(parameters, seed, kind, marked, count=1000):
    rows = [
        junction_trial(parameters, seed + i, kind, 1 if i % 2 == 0 else -1, i % 4 < 2, marked)
        for i in range(count)
    ]
    summary = choice_summary(rows)
    mirrors = [choice_summary([r for r in rows if r["side"] == sign]) for sign in [1, -1]]
    checks = {
        "completion": summary["completion"] >= 0.90,
        "reflection_completion": min(r["completion"] for r in mirrors) >= 0.85,
    }
    if kind == "asymmetric":
        checks["shallow"] = bool(
            summary["decided"] and abs(summary["first_fraction"] - 126 / 192) <= 0.08
        )
        checks["reflection_gap"] = bool(
            all(r["decided"] for r in mirrors)
            and abs(mirrors[0]["first_fraction"] - mirrors[1]["first_fraction"]) <= 0.10
        )
    else:
        checks["left_share"] = bool(summary["decided"] and 0.42 <= summary["left_fraction"] <= 0.58)
    return dict(
        seed=seed,
        geometry=kind,
        marked=marked,
        summary=summary,
        mirrors=mirrors,
        initial_load=[
            choice_summary([r for r in rows if r["loaded"] == value]) for value in (False, True)
        ],
        checks=checks,
        passed=all(checks.values()),
        rows=rows,
    )
