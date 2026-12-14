"""Audit recorded positions and material flows using only a published run archive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from colony.world.archive import inspect


def positions(xy, world):
    """Check all disc clearances at saved poses. This does not test between-frame sweeps."""
    cfg = world["physics"]
    r = cfg["radius"]
    extent = np.array([cfg["width"], cfg["height"]])
    gap = float(np.minimum(xy, extent - xy).min() - r)
    for x0, y0, x1, y1 in world["walls"]:
        segment = np.array([x1 - x0, y1 - y0])
        from_start = xy - [x0, y0]
        u = np.clip((from_start @ segment) / (segment @ segment), 0, 1)
        distance = np.linalg.norm(from_start - u[..., None] * segment, axis=2)
        gap = min(gap, float(distance.min() - r))
    if gap < -1e-9:
        raise ValueError(f"Wall penetration of {-gap} mm")
    pair_gap = None
    if xy.shape[1] > 1:
        # Bound working memory independently of recording duration.
        minimum = np.inf
        for start in range(0, len(xy), 128):
            points = xy[start : start + 128]
            for j in range(1, xy.shape[1]):
                delta = points[:, j : j + 1] - points[:, :j]
                minimum = min(minimum, np.einsum("...i,...i->...", delta, delta).min())
        pair_gap = float(np.sqrt(minimum) - 2 * r)
        if pair_gap < -1e-9:
            raise ValueError(f"Worker overlap of {-pair_gap} mm")
    return dict(minimum_wall_clearance_mm=gap, minimum_pair_clearance_mm=pair_gap)


def audit(folder):
    """Replay accepted transfers in event order, including both sides of each exchange."""
    folder = Path(folder)
    m, spec = inspect(folder)
    world = spec["world"]
    frames = pq.read_table(
        folder / "frames.parquet", columns=["tick", "worker", "x", "y", "volume", "sugar"]
    )
    workers = world["workers"]
    n = len(workers)
    ids = {b["id"]: i for i, b in enumerate(workers)}
    first = m["start"]
    length = m["stop"] - first
    expected = [
        t for t in range(first + 1, m["stop"] + 1) if t % spec["stride"] == 0 or t == spec["steps"]
    ]
    if not expected:
        raise ValueError("This audit requires at least one sampled frame")
    ticks = np.asarray(expected)
    np.testing.assert_array_equal(frames["tick"].to_numpy(), np.repeat(ticks, n))
    np.testing.assert_array_equal(frames["worker"].to_numpy(), np.tile(list(ids), len(ticks)))

    def pair(a, b):
        return np.column_stack((frames[a].to_numpy(), frames[b].to_numpy())).reshape(-1, n, 2)

    result = positions(pair("x", "y"), world)
    initial = np.asarray(m["initial"])[:, 4:6]
    limit = np.asarray([w["capacity"] for w in workers])
    # Each worker can make at most one accepted transaction at each step.
    changes = np.zeros((length + 1, n, 2))
    engaged = np.zeros((length + 1, n), bool)

    def exchange(t, worker, amount):
        i = ids[worker]
        if not 1 <= t <= length or engaged[t, i]:
            raise ValueError("Invalid or repeated same-tick resource transfer")
        changes[t, i] = amount
        engaged[t, i] = True

    stock = {
        s["id"]: np.asarray(q, dtype=float)
        for s, q in zip(world["feeders"], m["initial_ledger"]["stocks"], strict=True)
    }
    store = np.asarray(m["initial_ledger"]["stored"], dtype=float)
    before = np.zeros(length + 1)
    after = np.zeros(length + 1)
    types = [
        "drink",
        "store",
        "transfer",
        "discard",
        "refill",
        "supply",
        "replace",
        "consume",
        "deposit",
        "stroke",
        "erase",
    ]
    events = pq.read_table(
        folder / "events.parquet",
        filters=[("type", "in", types)],
        columns=["tick", "event_id", "type", "worker", "other", "volume", "sugar", "signal"],
    )
    event_ids = events["event_id"].to_numpy()
    if np.any(np.diff(event_ids) <= 0) or np.any(np.diff(events["tick"].to_numpy()) < 0):
        raise ValueError("Material events out of order")
    for e in events.to_pylist():
        tick = e["tick"] - first
        kind = e["type"]
        w, other = e["worker"], e["other"]
        if kind == "deposit":
            after[tick] += e["signal"]
            continue
        if kind in ("stroke", "erase"):
            before[tick] += e["signal"] if kind == "stroke" else -e["signal"]
            continue
        q = np.array([e["volume"], e["sugar"]])
        if not np.all(np.isfinite(q)) or np.any(q < 0):
            raise ValueError("Invalid transaction amount")
        if kind in ("drink", "refill", "supply", "replace", "discard"):
            stock[other] += -q if kind in ("drink", "discard") else q
            if stock[other].min() < -1e-9:
                raise ValueError("Overdrawn source")
        if kind == "drink":
            exchange(tick, w, q)
        if kind in ("store", "transfer"):
            exchange(tick, w, -q)
        if kind == "transfer":
            exchange(tick, other, q)
        if kind in ("consume", "store"):
            store += q if kind == "store" else -q
            if store.min() < -1e-9 or store[0] > world["nest"]["capacity"] + 1e-9:
                raise ValueError("Nest inventory out of range")
    ledger = m["ledger"]
    for site, q in zip(world["feeders"], ledger["stocks"], strict=True):
        np.testing.assert_allclose(stock[site["id"]], q, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(store, ledger["stored"], rtol=1e-8, atol=1e-9)
    changes[0] = initial
    np.cumsum(changes, axis=0, out=changes)
    if changes.min() < -1e-9 or np.any(changes[:, :, 0] > limit + 1e-9):
        raise ValueError("Out-of-range reconstructed crop")
    samples = changes[ticks - first]
    crops = pair("volume", "sugar")
    np.testing.assert_allclose(samples, crops, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(changes[-1], np.asarray(m["final"])[:, 4:6], rtol=1e-8, atol=1e-9)
    result.update(
        run=m["run"],
        poses=len(frames),
        worker_ticks=length * n,
        max_crop_volume_error_ul=float(np.max(abs(samples[:, :, 0] - crops[:, :, 0]))),
        max_crop_sugar_error_umol=float(np.max(abs(samples[:, :, 1] - crops[:, :, 1]))),
    )
    # A boundary change precedes evaporation. Movement deposits follow evaporation.
    cfg = world["physics"]
    decay = 2 ** (-m["dt"] / cfg["half_life"]) if cfg["half_life"] else 1.0
    signal = np.empty(length + 1)
    signal[0] = m["initial_ledger"]["signal"]
    for t in range(1, length + 1):
        signal[t] = (signal[t - 1] + before[t - 1]) * decay + after[t]
    np.testing.assert_allclose(signal[-1], ledger["signal"], rtol=1e-8, atol=1e-9)
    result["field_samples"] = 0
    if "fields.parquet" in m["sha256"]:
        fields = pq.ParquetFile(folder / "fields.parquet")
        for group in fields.iter_batches(batch_size=64, columns=["tick", "concentration"]):
            for t, values in zip(group.column(0), group.column(1), strict=True):
                grid = np.frombuffer(values.as_buffer(), dtype="<f4")
                if (
                    len(grid) != np.prod(m["field_shape"])
                    or not np.isfinite(grid).all()
                    or grid.min() < 0
                ):
                    raise ValueError("Invalid surface grid")
                expected = signal[t.as_py() - first]
                observed = grid.sum(dtype=np.float64) * cfg["cell"] ** 2
                # Grids are exported as float32. Bound the rounding at export
                # separately from the native double-precision mass tolerance.
                rounding = 0.5 * np.spacing(grid).sum(dtype=np.float64) * cfg["cell"] ** 2
                if abs(expected - observed) > rounding + 1e-9 + 1e-8 * abs(expected):
                    raise ValueError(f"Unexplained surface mass at tick {t.as_py()}")
                result["field_samples"] += 1
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", nargs="+", type=Path)
    print(json.dumps([audit(p) for p in cli.parse_args().folders], indent=2, allow_nan=False))
