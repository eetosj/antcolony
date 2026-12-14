"""Recalculate the Phase 2 gates from published records without running the simulator.

The limits below come from docs/phase2-protocol.md and PLAN.md. This module
deliberately avoids importing the production scoring or simulation code.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

RESULTS = Path(__file__).resolve().parents[1] / "world-results"
SCREEN = RESULTS / "screen-2"


def test_identified_workers_and_tracking_bands():
    data = json.loads((SCREEN / "tracking.json").read_text())
    workers = data["workers_data"]
    assert len(workers) == len({row["seed"] for row in workers}) == 46
    assert data["visits_per_worker"] == 4
    bands = {
        "speed_mm_s": (15.03121, 21.03841),
        "turn_deg": (19.43282, 23.44336),
        "drinking_s": (60.125, 81.25),
    }
    for key, (low, high) in bands.items():
        stats = [row["metrics"][key] for row in workers if key in row["metrics"]]
        assert len(stats) >= 40
        quartiles = np.percentile([row["median"] for row in stats], [25, 50, 75])
        assert low <= quartiles[1] <= high
        assert quartiles[0] < quartiles[2]
        saved = data["summary"][key]
        assert saved["total"] == sum(row["n"] for row in stats)
        assert [saved[k] for k in ("p25", "median", "p75")] == pytest.approx(quartiles)
    assert all(row["metrics"]["drinking_s"]["n"] == 4 for row in workers)


def test_fork_balance_failures_and_choices():
    trials = pq.read_table(SCREEN / "choices.parquet").to_pylist()
    assert len(trials) == len({t["seed"] for t in trials}) == 6000
    groups = defaultdict(list)
    for t in trials:
        groups[t["geometry"], t["uniform"]].append(t)
    saved = json.loads((SCREEN / "forks.json").read_text())
    expected = {(g, u) for g in ("asymmetric", "symmetric30", "symmetric60") for u in (True, False)}
    assert groups.keys() == {(r["geometry"], r["marked"]) for r in saved} == expected
    for report in saved:
        geometry = report["geometry"]
        rows = groups[geometry, report["marked"]]
        assert Counter((r["side"], r["loaded"]) for r in rows) == {
            (s, fed): 250 for s in (-1, 1) for fed in (True, False)
        }
        counts = Counter(r["arm"] for r in rows)
        for label in ("first", "second", "return", "missed", "timeout"):
            assert counts[label] == report["summary"][label]
        scored = [r for r in rows if r["arm"] in ("first", "second")]
        assert len(scored) >= 900
        fractions = []
        for side in (-1, 1):
            subset = [r for r in scored if r["side"] == side]
            assert len(subset) >= 425
            fractions.append(sum(r["arm"] == "first" for r in subset) / len(subset))
        # Recover physical side from the arena reflection, independently of the stored label.
        left = [(r["arm"] == "first") == (r["side"] == 1) for r in scored]
        assert left == [r["physical"] == "left" for r in scored]
        if geometry == "asymmetric":
            assert abs(counts["first"] / len(scored) - 126 / 192) <= 0.08
            assert abs(fractions[1] - fractions[0]) <= 0.10
        else:
            assert 0.42 <= sum(left) / len(left) <= 0.58


def test_matched_corridor_treatments():
    rows = pq.read_table(SCREEN / "corridor.parquet").to_pylist()
    paired = defaultdict(dict)
    for r in rows:
        key = (r["chemical"], r["side"])
        assert key not in paired[r["seed"]]
        paired[r["seed"]][key] = r
    assert len(paired) == 250
    for pair in paired.values():
        assert pair.keys() == {(enabled, sign) for enabled in (False, True) for sign in (-1, 1)}
        a, b = pair[False, 1], pair[False, -1]
        assert (a["tick"], a["arrived"], a["amount"]) == (b["tick"], b["arrived"], b["amount"])
        assert {"first": "second", "second": "first"}.get(a["arm"], a["arm"]) == b["arm"]
    report = json.loads((SCREEN / "corridor.json").read_text())
    assert report["paired_no_chemical_identical"] == len(paired)
    for enabled in (False, True):
        counts = Counter(r["arm"] for r in rows if r["chemical"] == enabled)
        summary = report["on" if enabled else "off"]
        assert summary["toward_mark"] == counts["first"]
        assert summary["other"] == counts["second"]
        assert summary["failures"] == 500 - counts["first"] - counts["second"]
        if enabled:
            assert counts["first"] > counts["second"]
        else:
            assert counts["first"] == counts["second"]


@pytest.mark.parametrize("graph,toward,away", [("male", 9, 9), ("fafb", 6, 10)])
def test_documented_neural_switches(graph, toward, away):
    # This checks the published diagnostic. It does not impose a target on future controllers.
    trials = json.loads((RESULTS / f"bridge-{graph}.json").read_text())["trials"]
    cut = trials["disconnected"]
    intact = trials["longer_reach"]
    assert cut["parameters"] == {**intact["parameters"], "disconnected": True}

    def choices(condition):
        by_seed = {r["seed"]: r["arm"] for r in condition["trials"]}
        assert len(by_seed) == len(condition["trials"]) == 32
        assert set(by_seed.values()) == {"first", "second"}
        return by_seed

    start, end = choices(cut), choices(intact)
    assert start.keys() == end.keys()
    changes = Counter((start[s], end[s]) for s in start)
    assert changes["second", "first"] == toward
    assert changes["first", "second"] == away


@pytest.mark.parametrize("layout", ["clustered", "spread"])
def test_full_loop_latency_budget(layout):
    name = "male-32-" + layout
    root = RESULTS / "performance"
    report = json.loads((root / (name + ".json")).read_text())
    samples = root / name
    for filename in ("scenario.json", "summary.json", "timing_ns.npy"):
        digest = hashlib.sha256((samples / filename).read_bytes()).hexdigest()
        assert digest == report["artifact_sha256"][filename]
    scenario = json.loads((samples / "scenario.json").read_text())
    summary = json.loads((samples / "summary.json").read_text())
    assert scenario["controller"]["graph"] == "male"
    assert len(scenario["world"]["workers"]) == summary["population"] == 32
    assert scenario["world"]["physics"]["dt"] == 0.01
    assert summary["duration_s"] == 600
    assert summary["samples"] == 32 * 60000 // scenario["stride"]
    assert summary["events"] == report["event_counts"]
    assert summary["accounting"]["balanced"] and not summary["accounting"]["double_claims"]
    ns = np.load(samples / "timing_ns.npy", allow_pickle=False)
    assert ns.shape == (60000, 3) and np.all(ns > 0)
    steps = ns.sum(axis=1) / 1e6
    measured = np.percentile(steps, [50, 95, 99, 100])
    saved = report["timing"]["synchronized_step"]
    assert measured == pytest.approx(
        [saved[k] for k in ("median_ms", "p95_ms", "p99_ms", "max_ms")]
    )
    assert np.count_nonzero(steps > 10) == report["over_10_ms"]
    assert measured[1] <= 10
    assert steps.sum() / 1000 <= report["timing"]["wall_s"] <= 600
    assert report["timing"]["wall_rate"] == pytest.approx(600 / report["timing"]["wall_s"])
    assert report["gpu"]["peak_increase_mib"] < 0.8 * report["gpu"]["start_free_mib"]


@pytest.mark.parametrize("name", ["arena", "corridor"])
def test_chronological_reconciliation(name):
    from experiments.world_audit import audit

    result = audit(RESULTS / "replays" / name)
    records = json.loads((RESULTS / "archive-checks.json").read_text())
    row = next(r for r in records if r["run"] == result["run"])
    for key in ("worker_ticks", "poses", "field_samples"):
        assert result[key] == row[key]
    assert result["max_crop_volume_error_ul"] == 0
    assert result["max_crop_sugar_error_umol"] == 0


def test_chronological_audit_rejects_bad_intermediate_crop(tmp_path):
    import shutil

    import pyarrow as pa

    from experiments.world_audit import audit

    # Final balances still agree. Update the file digest so that the
    # accounting test, rather than the file integrity check, must catch this.
    copy = tmp_path / "run"
    shutil.copytree(RESULTS / "replays" / "corridor", copy)
    path = copy / "frames.parquet"
    frames = pq.read_table(path)
    column = frames["volume"].to_numpy().copy()
    column[len(column) // 2] += 0.01
    index = frames.schema.get_field_index("volume")
    pq.write_table(frames.set_column(index, "volume", pa.array(column)), path)
    header = copy / "manifest.json"
    manifest = json.loads(header.read_text())
    manifest["sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    header.write_text(json.dumps(manifest))
    with pytest.raises(AssertionError, match="Not equal"):
        audit(copy)
