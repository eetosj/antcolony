"""Descriptive control-only checks for two Argentine-ant deposits.

These are deliberately simple NEW summaries of the archives, not replications
of the papers' model fits. Ants and colony fragments are the reporting units.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from collections import defaultdict

import h5py
import numpy as np

if __package__:
    from .inputs import RESULTS, SOURCES
else:
    from inputs import RESULTS, SOURCES


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=";"))


def summary(data):
    data = np.asarray(list(data), dtype=float)
    data = data[np.isfinite(data)]
    if not len(data):
        return {"n": 0}
    p25, median, p75 = np.percentile(data, [25, 50, 75])
    return {
        "n": len(data),
        "p25": round(float(p25), 5),
        "median": round(float(median), 5),
        "p75": round(float(p75), 5),
    }


def norm(x):
    return np.linalg.norm(x, axis=-1)


def track_windows(stream, threshold=0.95):
    """Read plain numerical HDF5 datasets without deserializing pickled metadata."""
    with h5py.File(stream, "r") as f:
        table = f["df_with_missing/table"]
        items = bytes(table.attrs["values_block_0_kind"])
        names = [
            b"head",
            b"gaster",
            b"center_solution_drop",
            b"top_left_A4_corner",
            b"top_right_A4_corner",
            b"bot_right_A4_corner",
            b"bot_left_A4_corner",
        ]
        positions = [items.index(b"V" + name + b"\n") for name in names]
        if sorted(positions) != positions:
            raise ValueError("Check landmark order")
        data = table[:]
    points = data["values_block_0"].reshape(len(data), 7, 3)
    # Median high-confidence fiducials. Approximate a top-down camera by an
    # affine transform. The A4 sheet spans 297 mm horizontally, 210 vertically.
    landmark = []
    for i in range(2, 7):
        good = points[:, i, 2] >= threshold
        if not good.any():
            return None
        landmark.append(np.median(points[good, i, :2], axis=0))
    food, tl, tr, br, bl = landmark
    basis = np.stack(((tr - tl + br - bl) / (2 * 297), (bl - tl + br - tr) / (2 * 210)))
    if np.linalg.cond(basis) > 1.3 or np.linalg.det(basis) <= 0:
        return None
    scale = np.linalg.inv(basis)
    xy = (points[:, :2, :2].mean(axis=1) - tl) @ scale
    reward = (food - tl) @ scale
    # Keep tracked free travel. Drop windows touching a wall or the reward zone.
    good = (
        (points[:, :2, 2] >= threshold).all(axis=1)
        & (norm(xy - reward) > 10)
        & (xy[:, 0] > 5)
        & (xy[:, 0] < 292)
        & (xy[:, 1] > 5)
        & (xy[:, 1] < 205)
    )
    # Non-overlapping displacements of 12 frames (0.4 s at 30 Hz).
    lag = 12
    a = np.arange(0, len(xy) - lag, lag)
    b = a + lag
    jumps = (norm(np.diff(xy, axis=0)) > 2.0) | (np.diff(data["index"]) != 1)
    bad = np.r_[0, np.cumsum(~good)]
    bad_jump = np.r_[0, np.cumsum(jumps)]
    ok = (bad[b + 1] == bad[a]) & (bad_jump[b] == bad_jump[a])
    delta = xy[b] - xy[a]
    speed = norm(delta) / 0.4
    moving = ok & (speed >= 10.0)  # 4 mm per 0.4 s, for a stable direction
    pair = moving[:-1] & moving[1:]
    angle = np.arctan2(delta[:, 1], delta[:, 0])
    turns = np.rad2deg(np.abs(np.angle(np.exp(1j * np.diff(angle)[pair]))))
    return len(a), speed[ok], turns


def travel(files, threshold=0.95, donors=None):
    visits = [
        r
        for r in records(files["visits"])
        if r["Treatment"] == "Control" and (donors is None or int(r["Donor_Colony"]) in donors)
    ]
    pairs = {(int(r["Ant"]), int(r["Visit"])) for r in visits}
    if len(pairs) != len(visits):
        raise ValueError("Duplicate visit")
    by_ant = defaultdict(list)
    for r in visits:
        by_ant[int(r["Ant"])].append(r)
    manual = {}
    for field in ("In_Duration_s", "Drinking_Duration_s", "Out_Duration_s"):
        means = []
        for rows in by_ant.values():
            values = [float(r[field]) for r in rows if r[field] != "NA"]
            if values:
                means.append(np.median(values))
        manual[field] = {**summary(means), "observed_visits": sum(r[field] != "NA" for r in visits)}
    tracking = defaultdict(list)
    rejected = []
    with zipfile.ZipFile(files["tracks"]) as z:
        names = {}
        for file in z.namelist():
            if file.startswith("__") or not file.endswith(".h5"):
                continue
            key = tuple(map(int, re.search(r"ant_(\d+)_visit_(\d+)_", file).groups()))
            if key in names:
                raise ValueError("Ambiguous track key")
            names[key] = file
        for key in sorted(pairs & names.keys()):
            result = track_windows(io.BytesIO(z.read(names[key])), threshold=threshold)
            if result is None:
                rejected.append(key)
            else:
                tracking[key[0]].append(result)
    speeds, turns, windows = [], [], 0
    for chunks in tracking.values():
        windows += sum(n for n, _, _ in chunks)
        speeds.append(np.concatenate([s for _, s, _ in chunks]))
        turns.append(np.concatenate([t for _, _, t in chunks]))

    def report(groups):
        return {
            "total": sum(map(len, groups)),
            "by_ant_medians": summary(np.median(x) for x in groups if len(x)),
            "by_ant_p95": summary(np.percentile(x, 95) for x in groups if len(x)),
        }

    return {
        "threshold": threshold,
        "ants": len(by_ant),
        "visits": len(visits),
        "donor_ids": len({r["Donor_Colony"] for r in visits}),
        "side_L": sum(r["Reward_Side"] == "L" for r in visits),
        "relocated_visits": sum(r["Number_Relocations"] != "0" for r in visits),
        "unmatched_tracks_ant_visit": sorted(pairs - names.keys()),
        "rejected_fiducials_ant_visit": rejected,
        "total_candidate_windows": windows,
        "duration_by_ant_medians": manual,
        "displacement_speed_mm_s": report(speeds),
        "moving_pair_absolute_turn_deg": report(turns),
    }


def counts(files):
    metadata = {
        r["Colony_ID"]: r for r in records(files["fragments"]) if r["Primed_Solution"] == "Control"
    }
    manual = [r for r in records(files["manual"]) if r["Colony_ID"] in metadata]
    phases = [r for r in records(files["phases"]) if r["Colony_ID"] in metadata]
    if len(phases) != len(metadata) * 2 or not all(
        r["Primed_Solution"] == "Control" for r in phases
    ):
        raise ValueError("Inconsistent metadata")
    # Keep the original frame clock. The release starts after frame zero.
    per_colony = {}
    with zipfile.ZipFile(files["counts"]) as z:
        for cid, meta in metadata.items():
            name = f"CTA_D6_ImageJ_ant_counts/CTA_D6_ImageJ_ant_count_colony_{cid}.csv"
            with z.open(name) as f:
                rows = list(
                    csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"), delimiter=";")
                )

            def for_side(side, rows=rows, cid=cid):
                selection = [
                    (int(r["Frame"]), int(r["Ant_Count"])) for r in rows if r["Side"] == side
                ]
                if len(dict(selection)) != len(selection):
                    raise ValueError(f"Duplicated frame in {cid}")
                return dict(selection)

            left, right = for_side("L"), for_side("R")
            if left.keys() != right.keys() or len(left) * 2 != len(rows):
                raise ValueError(f"Mismatched frames in {cid}")
            ids = np.array(sorted(left))
            if not np.all(np.diff(ids) == 1):
                raise ValueError(f"Gap in {cid}")
            total = np.array([left[f] + right[f] for f in ids])
            familiar = np.array([(left if meta["Primed_Side"] == "L" else right)[f] for f in ids])
            # Use only shared, complete 10-min bins. Skip minute 0..10 because
            # recordings start at different frames and differ at the end.
            bins = []
            for start in range(10, 230, 10):
                take = (ids >= start * 60) & (ids < (start + 10) * 60)
                assert take.sum() == 600
                denom = total[take].sum()
                bins.append(
                    {
                        "start_min": start,
                        "total": float(total[take].mean()),
                        "familiar_share": float(familiar[take].sum() / denom) if denom else np.nan,
                    }
                )
            per_colony[cid] = {"start": int(ids[0]), "frames": len(ids), "bins": bins}
    intervals = []
    for i in range(22):
        d = {cid: values["bins"][i] for cid, values in per_colony.items()}
        intervals.append(
            {
                "start_min": 10 * i + 10,
                "total": summary(b["total"] for b in d.values()),
                "share": summary(b["familiar_share"] for b in d.values()),
                "total_excluding_F": summary(b["total"] for cid, b in d.items() if cid != "F"),
            }
        )
    return {
        "control_fragments": sorted(metadata),
        "frames": sum(d["frames"] for d in per_colony.values()),
        "first_frame": [
            min(d["start"] for d in per_colony.values()),
            max(d["start"] for d in per_colony.values()),
        ],
        "abs_manual_difference": summary(
            abs(int(r["Ant_Count_ImageJ"]) - int(r["Ant_Count_Manual"])) for r in manual
        ),
        "plateau_onset_min_by_fragment": summary(
            np.mean([float(r["Begin_Plateau_Phase_min"]) for r in phases if r["Colony_ID"] == k])
            for k in metadata
        ),
        "bins": intervals,
    }


if __name__ == "__main__":
    files = {k: v.path() for k, v in SOURCES["ants"].items()}
    report = {
        "inputs": {k: v.sha256 for k, v in SOURCES["ants"].items()},
        "travel": travel(files),
        "counts": counts(files),
        "tracking_sensitivity": [travel(files, t) for t in (0.90, 0.975)],
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "ants.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["travel"])
    print({k: v for k, v in report["counts"].items() if k != "bins"})
