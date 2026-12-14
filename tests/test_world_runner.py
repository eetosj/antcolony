"""Replay and observer contracts. Tests without cached graphs run in CPU-only CI."""

import base64
import copy
import gzip
import json

import numpy as np
import pyarrow.parquet as pq
import pytest

from colony.graphs import GRAPH_DIR
from colony.world import ACT, F, Feeder, Nest, Worker, World
from colony.world.archive import inspect, matrix, record, verify
from colony.world.model import file_hash
from colony.world.observers import summarize
from colony.world.runner import Experiment, load_scenario, make_scenario
from colony.world.trace import trace
from colony.world.viewer import encode, export_html


def fixture(steps=137, **opts):
    w = World(
        [Worker(89, 15, 5, volume=0.3, concentration=0.4), Worker(11, 5, 5)],
        physics={"width": 30, "height": 18, "mark_rate": 3.0, "seed": 78},
        nest=Nest(15, 5, 3, 0.18),
        feeders=[Feeder(12, 5, 5, slots=1, volume=0.05, concentration=0.7)],
    )
    changes = [
        dict(tick=0, kind="stroke", start=[2, 5], end=[15, 5], mass=1.1),
        dict(tick=16, kind="chemical", enabled=False),
        dict(tick=23, kind="refill", source=12, volume=0.01, concentration=0.5),
        dict(tick=42, kind="replace", source=12, volume=0.1, concentration=0.9),
        dict(tick=42, kind="consume", volume=0.009),
        dict(tick=61, kind="chemical", enabled=True),
        dict(tick=63, kind="rotate", worker=89, radians=0.7),
        dict(tick=119, kind="clear"),
    ]
    return make_scenario("Test", w, steps, interventions=changes, stride=5, field_stride=20, **opts)


def test_sampling_never_skips_steps_or_changes_events():
    spec = fixture()
    a = Experiment(spec)
    primary = a.advance(a.steps, profile=True)
    b = Experiment({**spec, "stride": 1, "field_stride": 3})
    dense = b.advance(b.steps)
    np.testing.assert_array_equal(primary.events, dense.events)
    np.testing.assert_array_equal(a.world.state(), b.world.state())
    np.testing.assert_array_equal(a.world.field(), b.world.field())
    ticks = primary.frames[:, 0, F.TICK].astype(int)
    np.testing.assert_array_equal(ticks, [*range(5, 137, 5), 137])
    np.testing.assert_array_equal(primary.frames, dense.frames[ticks - 1])
    assert primary.timing.shape == (137, 3)
    assert a.world.ledger() == b.world.ledger()
    assert not np.any(dense.frames[16:61, :, [F.TRAIL_L, F.TRAIL_R]])
    assert dense.frames[61, 0, F.TRAIL_L] >= 0


@pytest.mark.parametrize("cut", [1, 16, 42, 63, 70, 119, 135])
def test_pause_resume_and_record(tmp_path, cut):
    spec = fixture()
    full = Experiment(spec)
    ref = full.advance(full.steps)
    exp = Experiment(spec)
    left = exp.advance(cut)
    exp.save(tmp_path / "pause.npz")
    resumed = Experiment(spec)
    resumed.load(tmp_path / "pause.npz")
    right = resumed.advance(resumed.steps - cut)
    for k in ("frames", "events"):
        np.testing.assert_array_equal(
            np.concatenate([getattr(x, k) for x in [left, right]]), getattr(ref, k)
        )
    assert full.world.ledger() == resumed.world.ledger()
    np.testing.assert_array_equal(full.world.field(), resumed.world.field())
    resumed.load(tmp_path / "pause.npz")
    out = tmp_path / "resume"
    m = record(resumed, out, chunk=13, checkpoint=True)
    assert verify(out) == m["run"] and m["start"] == cut
    assert (out / "end.npz").exists()
    assert (out / "start.npz").exists()


def test_fork_may_only_change_future_and_observation_schedule(tmp_path):
    spec = fixture()
    a = Experiment(spec)
    a.advance(42)
    a.save(tmp_path / "pause.npz")
    changed = copy.deepcopy(spec)
    changed["interventions"][3]["concentration"] = 0.5
    b = Experiment(changed)
    with pytest.raises(ValueError, match="scenario mismatch"):
        b.load(tmp_path / "pause.npz")
    b.load(tmp_path / "pause.npz", fork=True)
    np.testing.assert_array_equal(a.world.state(), b.world.state())
    before = a.advance(1)
    after = b.advance(1)
    assert not np.array_equal(before.events, after.events)
    for which in ("world", "interventions"):
        other = copy.deepcopy(spec)
        if which == "world":
            other["world"]["workers"][0]["angle"] = 0.01
        else:
            other["interventions"][0]["mass"] = 1.2
        candidate = Experiment(other)
        with pytest.raises(ValueError):
            candidate.load(tmp_path / "pause.npz", fork=True)
        assert candidate.ticks == 0


def test_manifest_typed_rows_and_independent_ledger(tmp_path):
    path = tmp_path / "trial"
    m = record(Experiment(fixture()), path, chunk=17, checkpoint_tick=33)
    assert m["stop"] == 137 and m["engine"]["kind"] == "comparison"
    assert (path / "middle.npz").exists()
    assert verify(path) == m["run"]
    assert inspect(path)[0] == m
    events = pq.read_table(path / "events.parquet")
    np.testing.assert_array_equal(events["event_id"].to_numpy(), np.arange(m["event_count"]))
    assert all(v == m["run"] for v in events["run"].to_pylist())
    assert {"refill", "supply", "consume", "replace", "store", "discard", "drink"} - set(
        events["type"].to_pylist()
    ) == {"refill"}
    info = json.loads((path / "summary.json").read_text())
    assert info["accounting"]["balanced"] and info["accounting"]["double_claims"] == 0
    assert sum(info["sampled_worker_seconds"].values()) == pytest.approx(137 * 2 * 0.01)
    assert info["delivered_umol"] > 0
    assert info["sources"][0]["drinkers"] == 1
    assert trace(path, 10, 89)["controller"] == "comparison"
    with pytest.raises(ValueError):
        trace(path, 7, 89)
    with pytest.raises(FileExistsError):
        record(Experiment(fixture()), path)
    wrong = copy.deepcopy(m)
    wrong["final"][0][5] += 0.01
    with pytest.raises(ValueError, match="balance"):
        summarize(path, wrong, fixture())
    with (path / "frames.parquet").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        inspect(path)


def test_empty_event_table_and_no_sample_yet(tmp_path):
    w = World([Worker(1, 10, 10)])
    spec = make_scenario("Short", w, 50, stride=5)
    path = tmp_path / "short"
    m = record(Experiment(spec), path, until=2, chunk=1, fields=False, profile=False)
    assert m["event_count"] == 0 and verify(path) == m["run"]
    assert "timing_ns.npy" not in m["sha256"]
    with pytest.raises(ValueError, match="No complete frames"):
        encode(path)
    out = tmp_path / "long"
    record(Experiment(spec), out, fields=False)
    meta, blobs = encode(out)
    assert meta["fieldTicks"] == []
    assert not gzip.decompress(base64.b64decode(blobs["flux"]))


def test_html_does_not_modify_archive_or_allow_html_injection(tmp_path):
    spec = fixture()
    spec["title"] = "</script><img src=x onerror=alert(1)>"
    path = tmp_path / "trial"
    m = record(Experiment(spec), path, chunk=11)
    viewer = tmp_path / "viewer.html"
    export_html(path, viewer, first=36, last=54)
    body = viewer.read_text()
    assert "<img src=x" not in body
    assert "https://" not in body and "http://" not in body
    info, parts = encode(path, first=36, last=54)
    assert info["ticks"] == [40, 45, 50] and info["fieldTicks"] == [40]
    data = np.frombuffer(gzip.decompress(base64.b64decode(parts["frames"])), dtype="<f4")
    assert len(data) == 3 * 2 * info["stride"]
    assert m["sha256"] == {p: file_hash(path / p) for p in m["sha256"]}
    with pytest.raises(ValueError):
        export_html(path, path / "bad.html")
    for first, last in [(-1, 40), (30, 14), (1, 180)]:
        with pytest.raises(ValueError):
            encode(path, first=first, last=last)


@pytest.mark.parametrize(
    "event",
    [
        dict(kind="text", tick=17),
        dict(kind="consume", volume=-1, tick=5),
        dict(kind="motor", enabled=True, tick=3),
        dict(kind="rotate", tick=5, radians=1, worker=512),
        dict(kind="replace", tick=5, source=11, concentration=0.7, volume=1),
        dict(kind="clear", tick=-1),
        dict(kind="clear", tick=137),
        dict(kind="chemical", enabled=1, tick=4),
        dict(kind="chemical", enabled=True, path=[4, 5], tick=4),
    ],
)
def test_bad_interventions(event):
    with pytest.raises(ValueError):
        Experiment({**fixture(), "interventions": [event]})


def test_same_seed_with_external_control_disabled():
    spec = fixture()
    spec["world"]["physics"]["chemical"] = False
    spec["interventions"] = [dict(tick=0, kind="stroke", start=[3, 5], end=[15, 5], mass=1.0)]
    a = Experiment(spec)
    b = Experiment({**spec, "interventions": []})
    np.testing.assert_array_equal(a.advance(a.steps).frames, b.advance(b.steps).frames)
    assert a.world.field().sum() > 0 and b.world.field().sum() == 0


def test_reproducible_builtin_scenarios():
    from experiments.world_scenarios import arena, corridor, twin_arms

    assert arena() == load_scenario("arena")
    assert corridor() == load_scenario("corridor")
    assert twin_arms() == load_scenario("fork")
    assert twin_arms(False) == load_scenario("fork-off")
    assert arena(32, steps=60000, dense=True) == load_scenario("performance")
    for n in (50, 128):
        for dense in (False, True):
            assert len(arena(n, dense=dense)["world"]["workers"]) == n


def test_run_with_corrupted_checkpoint_is_not_published(tmp_path):
    a = Experiment(fixture())
    a.advance(42)
    a.save(tmp_path / "pause.npz")
    with np.load(tmp_path / "pause.npz", allow_pickle=False) as saved:
        table = dict(saved)
    table["mass"][0, 0] += 1
    np.savez(tmp_path / "pause.npz", **table)
    before = a.world.state()
    with pytest.raises(ValueError):
        a.load(tmp_path / "pause.npz")
    np.testing.assert_array_equal(a.world.state(), before)
    with pytest.raises(ValueError):
        record(a, tmp_path / "bad", until=200)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("graph", ["male", "fafb"])
def test_real_graph_archive_and_delayed_cuts(tmp_path, graph):
    if not (GRAPH_DIR / graph / "manifest.json").exists():
        pytest.skip("Prepare the measured graph to run this integration test")
    from colony import _native

    backend = "cuda" if _native.cuda_available() else "cpu"
    spec = fixture(controller={"kind": "neural", "graph": graph, "delay": 3, "noise": 0.13})
    spec["steps"] = 31
    spec["stride"] = 1
    spec["interventions"] = [
        spec["interventions"][0],
        dict(tick=10, kind="receptors", enabled=False),
        dict(tick=15, kind="motor", enabled=False, channels=["DNa02_L"]),
        dict(tick=19, kind="receptors", enabled=True),
        dict(tick=27, kind="motor", enabled=False),
    ]
    exp = Experiment(spec, backend=backend, threads=3)
    path = tmp_path / "trial"
    m = record(exp, path, checkpoint_tick=17, chunk=6)
    assert verify(path) == m["run"]
    steps = pq.read_table(path / "probes.parquet")
    drives = matrix(steps["input"]).reshape(31, 2, -1)
    assert not drives[:3].any()
    assert drives[3:10].any() and not drives[10:19].any() and drives[19:].any()
    frames = pq.read_table(path / "frames.parquet")
    for action in ACT:
        readings = frames[action].to_numpy().reshape(31, 2)
        assert not readings[27:].any()
        desc = trace(path, 24, 89, action)
        assert abs(desc["reconstruction_error"]) < 1e-10
        assert desc["drive_from_boundary"] == 20
        assert desc["inputs"][0]["cells"][0]["id"].isdigit()
        assert {x["label"] for x in desc["contributions"] if not x["enabled"]} == {"DNa02_L"}
    exp.load(path / "middle.npz")
    result = exp.advance(14)
    np.testing.assert_array_equal(
        result.frames[:, :, F.VOLUME], frames["volume"].to_numpy().reshape(31, 2)[17:]
    )
    np.testing.assert_array_equal(
        result.neural["activity"], matrix(steps["activity"]).reshape(31, 2, -1)[17:]
    )
    assert exp.world.ledger() == m["ledger"]
    info, parts = encode(path)
    assert info["graph"]["neuron_slots"] > 130000 and parts["frames"]
    assert info["ports"]["probes"][0]["id"].isdigit()


def test_neural_worker_identity_and_mask_restore(tmp_path):
    if not (GRAPH_DIR / "male" / "manifest.json").exists():
        pytest.skip("Prepare the measured graph first")
    from colony import Graph, _native
    from colony.world import SENSE
    from colony.world.neural import Neural

    backend = "cuda" if _native.cuda_available() else "cpu"
    g = Graph("male")
    ids = [3, 60, 11]
    perm = [1, 2, 0]
    a = Neural(g, ids, 0.01, backend=backend, threads=2, seed=625)
    b = Neural(g, [ids[x] for x in perm], 0.01, backend=backend, threads=2, seed=625)
    rng = np.random.default_rng(216)
    for t in range(12):
        obs = rng.random((3, len(SENSE)))
        action, x, y, z = a.advance(obs)
        other = b.advance(obs[perm])
        for before, after in zip([action, x, y, z], other, strict=True):
            np.testing.assert_allclose(before[perm], after, atol=1e-10, rtol=0)
    state, arrays = a.snapshot()
    with pytest.raises(ValueError):
        b.restore(state, arrays)
    # Intervene on only one worker. Other private histories remain identical.
    b = Neural(g, ids, 0.01, backend=backend, threads=2, seed=625)
    b.restore(state, arrays)
    for t in range(12):
        obs = rng.random((3, len(SENSE)))
        other = obs.copy()
        other[1, :2] = 0
        a.advance(obs)
        b.advance(other)
    _, x = a.brain.snapshot()
    _, y = b.brain.snapshot()
    np.testing.assert_array_equal(x[:, [0, 2]], y[:, [0, 2]])
    assert np.max(abs(x[:, 1] - y[:, 1])) > 0.01
