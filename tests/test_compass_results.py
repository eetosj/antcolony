"""Re-score the published phase 3 observations without a GPU or a cached graph."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from colony.graphs import digest
from colony.world.archive import inspect
from colony.world.model import file_hash, fingerprint
from colony.world.trace import trace
from colony.world.viewer import export_html
from experiments.world_audit import audit

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "compass-results"
RETURN = RESULTS / "return"


@pytest.fixture(params=[0, 1], ids=["pilot-screen", "final-screen"])
def screen(request):
    return RESULTS / f"screen-{request.param}"


def load(screen, name):
    return json.loads((screen / (name + ".json")).read_text())


def test_experiment_freeze_and_provenance(screen, tmp_path):
    frozen = load(screen, "frozen")
    version = frozen["round"]
    assert frozen == json.loads((RESULTS / f"lock-{version}.json").read_text())
    assert frozen["seed"] == 3100001 + 100000 * version
    assert screen.name == f"screen-{version}"
    report = load(screen, "report")
    assert frozen.pop("id") == fingerprint(frozen) == report["id"]
    root = ROOT
    if version == 0:
        # Never roll back actual sources. Recreate the first lock in isolation.
        root = tmp_path
        for path in frozen["hashes"]:
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, root / path)
        subprocess.run(["git", "apply", RESULTS / "round-1-to-0.patch"], cwd=root, check=True)
    for k, v in frozen["hashes"].items():
        assert file_hash(root / k) == v
    for k, v in report["output_sha256"].items():
        assert file_hash(screen / k) == v
    assert report["passed"] and all(report["checks"].values())


def test_sustained_sign_and_reversal(screen):
    pulse = load(screen, "pulses")
    t = np.array(pulse["turns"])
    assert np.isfinite(t).all() and np.abs(t).max() <= 1
    signed = t * np.array([1, 1, -1, -1])
    assert np.min(signed[65:105]) > 0.05 and np.max(signed[130:170]) < -0.05
    # Loss and receptor cut under a physically present cue.
    for ticks in [slice(192, 200), slice(260, 275)]:
        assert np.max(abs(t[ticks, :2] - t[ticks, 2:])) < 0.02
    assert np.max(abs(t[-1])) < 0.01


def test_decode_compass_from_raw_cells(screen):
    m, _ = inspect(RETURN)
    cells = [c for c in m["engine"]["ports"]["probes"] if c["cell"] == "EPG"]
    with np.load(screen / "compass.npz", allow_pickle=False) as archive:
        rates, target = archive["rates"], archive["target"]
        assert rates.shape == (8900, 4, 46)
        assert [str(i) for i in archive["ids"]] == [c["id"] for c in cells]
    assert np.max(abs(rates)) < 1
    # Recover the 16 sectors from the labels, independently of the model projection.
    groups = {}
    for i, c in enumerate(cells):
        label = c["label"].split("#")[0].split("_")[-1]
        angle = (1 if label[0] == "R" else -1) * (int(label[1]) - 0.75) * np.pi / 4
        groups.setdefault(angle, []).append(i)
    assert len(groups) == 16
    peak = sum(rates[:, :, ii].mean(axis=2) * np.exp(1j * a) for a, ii in groups.items()) / 8
    assert np.min(abs(peak[40:, :2])) > 0.2
    errors = abs(np.rad2deg(np.angle(peak * np.exp(-1j * target))))
    stored = load(screen, "darkness")
    for key, rows in [
        ("tracking_deg", errors[40:300, :2]),
        ("dark_deg", errors[300:1000, :2]),
        ("yaw_cut_deg", errors[300:1000, 2:]),
    ]:
        assert np.median(rows) == pytest.approx(stored[key], abs=0.0001)
    assert stored["tracking_deg"] < 15 and stored["dark_deg"] < 15
    assert stored["yaw_cut_deg"] > stored["dark_deg"] + 20
    assert np.max(errors[8799, :2]) < 15
    stationary = peak[1099:8600, :2]
    assert np.max(abs(np.rad2deg(np.angle(stationary / stationary[0])))) < 15
    assert np.linalg.norm(np.array(stored["path_mm"]), axis=1).min() > 40


def test_branch_exits_from_positions(screen):
    report = load(screen, "branches")
    with np.load(screen / "branches.npz", allow_pickle=False) as z:
        poses = z["poses"]
    assert poses.shape == (128, 600, 5)
    sets = {}
    correct = {-1: 0, 1: 0}
    for r, f in zip(report["trials"], poses, strict=True):
        assert digest(f) == r["pose_sha256"]
        side = r["side"]
        pair = sets.setdefault(r["seed"], {})
        assert (r["cut"], side) not in pair
        pair[r["cut"], side] = f
        xy = f[:, 0] + 1j * f[:, 1] - (40 + 40j)
        entry = np.flatnonzero((xy.real > -7) & (abs(xy.imag) <= 2.5))[0]
        exits = []
        for label, deg in zip(
            ("first", "second", "return"), [30 * side, -30 * side, 180], strict=True
        ):
            arm = xy[entry:] * np.exp(-1j * np.deg2rad(deg))
            exits.extend(
                (entry + k + 1, label)
                for k in np.flatnonzero((arm.real >= 7) & (abs(arm.imag) <= 2.5))
            )
        tick, choice = min(exits, default=(None, "timeout"))
        assert (tick, choice) == (r["tick"], r["arm"])
        if not r["cut"]:
            correct[side] += int(choice == "first")
    assert len(sets) == 32
    for pair in sets.values():
        np.testing.assert_array_equal(pair[True, 1], pair[True, -1])
    assert sum(correct.values()) >= 48 and min(correct.values()) >= 22


def matrix(screen, name, table, rows):
    data = pq.read_table(screen / f"{name}-{table}.parquet")
    return {col: data[col].to_numpy().reshape(rows, 32) for col in data.column_names}


@pytest.mark.parametrize("name", ["intact", "travel", "taste", "nest"])
def test_accounting_and_delivery(screen, name):
    ledger = matrix(screen, name, "ledger", 12000)
    poses = matrix(screen, name, "poses", 1200)
    report = load(screen, name)
    trials = report["trials"]
    reference = load(screen, "intact")["trials"]
    assert [r["world"] for r in reference] == [r["world"] for r in trials]
    assert len({r["world"] for r in trials}) == 32
    ids = np.array([r["worker"] for r in trials])
    assert (ledger["worker"] == ids).all() and (poses["worker"] == ids).all()
    assert (ledger["tick"] == np.arange(1, 12001)[:, None]).all()
    np.testing.assert_array_equal(poses["tick"], ledger["tick"][9::10])
    if screen.name == "screen-1":
        limits = np.array([t["max_speed_mm_s"] for t in trials])
        peaks = np.array([t["peak_speed_mm_s"] for t in trials])
        np.testing.assert_array_equal(limits, [t["max_speed_mm_s"] for t in reference])
        assert np.all((limits >= 42 * 0.82) & (limits <= 42 * 1.18))
        assert np.unique(limits).size == 32 and np.ptp(limits) > 10
        # A chord between 10 Hz poses bounds the peak 100 Hz speed from below.
        xy = poses["x"] + 1j * poses["y"]
        lower = np.max(abs(np.diff(xy, axis=0)), axis=0) * 10
        assert np.all((lower <= peaks + 1e-9) & (peaks <= limits))
        assert np.ptp(lower) > 4
    assert ledger["nest"][0].all() and not ledger["food"][0].any()
    intake = ledger["intake"]
    home = -ledger["exchange"]
    assert np.all((intake >= 0) & (home >= 0) & (intake * home == 0))
    assert np.all(intake <= ledger["food"] * (0.3 / 72 / 100) + 1e-12)
    assert np.all(home <= ledger["nest"] * (0.05 / 100) + 1e-12)
    loads = np.cumsum(intake - home, axis=0)
    assert loads.min() >= -1e-9 and loads.max() <= 0.3 + 1e-9
    np.testing.assert_allclose(loads[9::10], poses["volume"], atol=1e-9)
    c = np.array([r["concentration"] for r in trials])
    np.testing.assert_allclose(loads[9::10] * c, poses["sugar"], atol=1e-9)
    np.testing.assert_allclose(
        np.column_stack((home.sum(axis=0), home.sum(axis=0) * c)),
        [r["stored"] for r in trials],
        atol=1e-9,
    )
    success = home.sum(axis=0) >= 0.15
    assert success.sum() == report["deliveries"]
    for j in np.flatnonzero(success):
        start = np.flatnonzero(intake[:, j] > 0)[0]
        leave = start + np.flatnonzero(ledger["food"][start:, j] == 0)[0]
        returned = np.flatnonzero(home[:, j] > 0)[0]
        delivered = np.flatnonzero(np.cumsum(home[:, j]) >= 0.15)[0]
        assert start < leave <= returned <= delivered
        assert [start + 1, leave + 1, returned + 1, delivered + 1] == [
            trials[j][k] for k in ["first_drink", "first_exit", "first_store", "half_crop"]
        ]
    if name == "intact":
        assert success.sum() >= 24
        for key in ["bend", "open_end", "gap"]:
            group = np.array([bool(t[key]) for t in trials])
            assert group.sum() == 16
            assert min(success[group].sum(), success[~group].sum()) >= 10
    elif name == "travel":
        assert success.sum() < load(screen, "intact")["deliveries"]
    elif name == "taste":
        assert not intake.any()
    else:
        assert not home.any() and intake.any()
    times = np.load(screen / (name + "-ns.npy"), allow_pickle=False)
    assert times.shape == (12000,) and times.min() > 0
    assert np.percentile(times, 95) / 1e6 == pytest.approx(report["timing"]["p95_ms"])
    assert np.count_nonzero(times > 10_000_000) == report["timing"]["over_10_ms"]


def test_return_example_and_trace():
    m, spec = inspect(RETURN)
    assert m["stop"] == 12000 and m["dt"] == 0.01
    assert m["ledger"]["stored"][0] >= 0.15
    assert m["engine"]["graph"]["graph"]["neuron_slots"] == 166700
    assert {e["kind"] for e in spec["interventions"]} == {"stroke"}
    assert all(e["tick"] == 0 for e in spec["interventions"])
    frames = pq.read_table(RETURN / "frames.parquet")
    drink = frames["intake"].to_numpy() > 0
    unload = frames["exchange"].to_numpy() < 0
    turn = np.argmax(abs(frames["turn"].to_numpy()) * drink)
    for action, j in [("drink", np.argmax(drink)), ("turn", turn), ("release", np.argmax(unload))]:
        tick = frames["tick"][int(j)].as_py()
        result = trace(RETURN, tick, 0, action)
        assert abs(result["command"]) > 0.01 and abs(result["reconstruction_error"]) < 1e-10
        assert len(result["inputs"]) == 9 and len(result["internal_drives"]) == 46 + 45 + 24
        assert result["compass"]["epg"]["cells"] == 46
        if action == "turn":
            assert result["compass"]["fc2_drive"]["degrees"] is not None
    t = np.load(RETURN / "timing_ns.npy", allow_pickle=False).sum(axis=1) / 1e6
    assert np.percentile(t, 95) <= 10 and m["performance"]["wall_rate"] >= 1
    assert audit(RETURN)["max_crop_sugar_error_umol"] == 0


def test_in_meal_restart_and_controls():
    m, _ = inspect(RETURN)
    control = load(RESULTS, "return-controls")
    assert control["run"] == m["run"] and control["audit"] == audit(RETURN)
    resume = control["continuation"]
    start = resume["resumed_from"]
    assert start == m["checkpoint_tick"] == 3600 and resume["through"] == m["stop"]
    for kind in ("events", "fields", "frames", "probes"):
        recorded = pq.read_table(
            RETURN / (kind + ".parquet"), columns=["tick"], filters=[("tick", ">", start)]
        )
        assert len(recorded) == resume["equal_rows"][kind]
    cuts = control["perturbations"]
    conditions = cuts["treatments"]
    intact = conditions["intact"]
    interval = [("tick", ">", start), ("tick", "<=", cuts["through"])]
    frames = pq.read_table(RETURN / "frames.parquet", filters=interval)
    at_food = frames["food"].to_numpy() > 0
    assert 0 < frames["volume"][0].as_py() < 0.3
    assert frames["tick"][int(np.argmin(at_food))].as_py() == intact["first_sample_away"]
    assert np.max(abs(frames["turn"].to_numpy()[at_food])) == intact["turn_peak_at_food"]
    assert intact["stored"] == m["ledger"]["stored"]
    assert abs(intact["angle_change_before_leaving_deg"]) > 150
    for name in ("travel", "goal", "coincidence", "compass"):
        cut = conditions[name]
        assert cut["stored"] == [0, 0]
        assert abs(cut["angle_change_before_leaving_deg"]) < 10
        assert cut["turn_peak_at_food"] < intact["turn_peak_at_food"] / 2


def test_example_html_matches(tmp_path):
    import base64
    import gzip
    import re

    def unpack(html):
        pattern = r'id="data-[a-z]+">([^<]+)'
        return re.sub(pattern, "", html), [
            gzip.decompress(base64.b64decode(x)) for x in re.findall(pattern, html)
        ]

    exported = export_html(RETURN, tmp_path / "return.html")
    assert unpack(exported.read_text()) == unpack((ROOT / "Colony-return-replay.html").read_text())
