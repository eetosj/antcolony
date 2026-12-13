"""Protocol and package checks. Tiny, pinned in-test data keeps CPU CI self-contained."""

import importlib
import json

import numpy as np
import pytest

from colony import Brain, Graph, graphs
from colony.protocols import Ports, run_trace

replayer = importlib.import_module("colony.replay")


@pytest.fixture()
def package(tmp_path, monkeypatch):
    # A fixture with deliberately non-contiguous source IDs above the FP64 exact range.
    key = "fixture"
    data = {
        "indptr": np.array([0, 0, 0, 1, 2, 3, 4], np.int32),
        "indices": np.array([0, 1, 2, 3], np.int32),
        "weights": np.array([1.0, 1.0, -1.0, -1.0], np.float32),
        "counts": np.ones(4, np.int32),
        "order": np.arange(6, dtype=np.int32),
        "ids": 2**59 + np.arange(6, dtype=np.int64) * 3,
        "cell": np.repeat(["ORN_DM1", "DM1_lPN", "DNa02"], 2),
        "hemi": np.array(["L", "R"] * 3),
    }
    frozen = {
        "arrays": {k: graphs.digest(v) for k, v in data.items()},
        "inputs": {},
        "expected": {},
        "graph": {"neuron_slots": 6, "pairs": 4},
    }
    monkeypatch.setitem(graphs.RELEASES, key, frozen)
    monkeypatch.setitem(graphs.NAMES, key, "Test")
    monkeypatch.setitem(graphs.SOURCES, key, {})
    folder = tmp_path / key
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps(graphs.manifest(key)))
    for k, v in data.items():
        np.save(folder / (k + ".npy"), v)
    return Graph(key, tmp_path)


def test_integrity(package, tmp_path):
    g = package
    assert g.row(str(2**59 + 3)) == 1
    assert g.select("DNa02", "L").tolist() == [4]
    with pytest.raises(ValueError):
        g.row(float(2**59 + 3))
    with pytest.raises(ValueError):
        g.arrays["indices"][0] = 5
    with pytest.raises(TypeError):
        g.arrays["indices"] = None
    np.save(g.path / "indices.npy", np.zeros(g.pairs, np.int32))
    with pytest.raises(ValueError, match="Digest"):
        Graph(g.key, tmp_path)
    (g.path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        Graph(g.key, tmp_path)


def test_reference_and_checkpoint(package, tmp_path):
    g = package
    ports = Ports(g)
    u = np.array([[0, 1, 1], [0, 0.2, 0.2]], np.float32)
    a = Brain(g, 3, ports.inputs, ports.probes, backend="cpu", threads=1)
    b = Brain(g, 3, ports.inputs, ports.probes, backend="reference")
    np.testing.assert_allclose(a.step(u, 5), b.step(u, 5), atol=2e-6)
    path = tmp_path / "brain.npz"
    a.save(path)
    b.reset()
    b.load(path)
    assert a.ticks == b.ticks == 5
    np.testing.assert_array_equal(a.snapshot()[1], b.snapshot()[1])
    out = a.step(u, 8)
    np.testing.assert_array_equal(out[:, 1], out[:, 2])
    np.testing.assert_array_equal(out[:, 0], 0.0)
    a.load(path)
    np.testing.assert_array_equal(a.step(u, 8), out)
    with pytest.raises(ValueError, match="match"):
        Brain(g, 3, ports.inputs[::-1], ports.probes, backend="reference").load(path)
    with np.load(path, allow_pickle=False) as f:
        meta = f["metadata"]
        state = f["state"]
    state[0, 0] += 1
    np.savez(path, state=state, metadata=meta)
    with pytest.raises(ValueError, match="checkpoint"):
        a.load(path)
    assert a.ticks == 13


@pytest.mark.parametrize("backend", ["cpu", "reference"])
def test_public_validation(package, backend):
    g = package
    for channels in ([-1], [0, 0], [1.5], [6], [True], [[0]]):
        with pytest.raises(ValueError):
            Brain(g, 4, channels, backend=backend)
    b = Brain(g, 3, [0], [2], backend=backend)
    for u in (np.zeros((2, 3)), np.full((1, 3), np.nan)):
        with pytest.raises(ValueError):
            b.step(u)
    with pytest.raises(ValueError):
        b.step(np.ones((1, 3)), 0)
    with pytest.raises(ValueError):
        b.restore(np.zeros((3, 6)))
    assert b.ticks == 0


def test_record_replay_and_tamper(package, tmp_path, monkeypatch):
    folder = tmp_path / "run"
    html = tmp_path / "view.html"
    monkeypatch.setattr(replayer, "Graph", lambda key: Graph(key, tmp_path))
    meta = run_trace(package, "cpu", 1, 3, 20, 42, folder)
    assert meta["silent_worker"] == 2
    assert meta["ports"]["probes"][0]["id"] == str(2**59 + 6)
    assert replayer.replay(folder, "cpu", 1, True, html) == 0.0
    assert "__TRACE_DATA__" not in html.read_text()
    assert replayer.replay(folder, "reference") <= 2e-5
    with np.load(folder / "trace.npz", allow_pickle=False) as f:
        data = dict(f)
    assert not data["activity"][:, :, -1].any()
    assert np.any(data["activity"][:, 0, 0])
    data["stimulus"][0, 0, 0] += 0.01
    np.savez(folder / "trace.npz", **data)
    with pytest.raises(ValueError, match="stimulus"):
        replayer.replay(folder, "cpu", 1)


@pytest.mark.parametrize(
    "key,neurons,pairs,contacts",
    [("male", 166700, 25582938, 124177617), ("fafb", 139255, 15091983, 54492922)],
)
def test_release_pins(key, neurons, pairs, contacts):
    meta = graphs.manifest(key)
    assert meta["graph"]["neuron_slots"] == neurons
    assert meta["graph"]["pairs"] == pairs
    assert meta["graph"]["synapses"] == contacts
    assert {k: v["sha256"] for k, v in meta["inputs"].items()} == graphs.RELEASES[key]["inputs"]
    assert all(len(v) == 64 for v in meta["sha256"].values())
