"""Private neural history, controls, checkpointing and I/O of the phase 3 adapter."""

from copy import deepcopy

import numpy as np
import pytest

from colony import Graph
from colony.brain import native
from colony.graphs import GRAPH_DIR
from colony.world.compass import Compass, private_product
from colony.world.model import ACT, SENSE, Sense
from colony.world.runner import Experiment, load_scenario
from experiments.compass_scenarios import demonstration, trial
from experiments.return_trial import scenario


@pytest.fixture(scope="module")
def graph():
    if not (GRAPH_DIR / "male" / "manifest.json").exists():
        pytest.skip("Prepare the measured MaleCNS graph for this test")
    return Graph("male")


@pytest.fixture(scope="module")
def backend():
    return "cuda" if native().cuda_available() else "cpu"


def test_rebuild_example_and_reject_bad_policy():
    spec = load_scenario("return")
    assert spec == demonstration()
    with pytest.raises(ValueError, match="Unknown neural adapter"):
        Experiment({**spec, "controller": {**spec["controller"], "adapter": "unknown"}})
    with pytest.raises(ValueError, match="intervention"):
        Experiment(
            {
                **spec,
                "controller": {"kind": "comparison"},
                "interventions": [dict(tick=1, kind="circuit", enabled=False)],
            }
        )


def test_export_all_held_out_conditions():
    for i in range(32):
        baseline = scenario(i, "intact")
        for condition in ("travel", "taste", "nest"):
            altered = scenario(i, condition)
            assert altered["world"] == baseline["world"]
            assert altered["controller"] == baseline["controller"]
            assert altered["interventions"][:-1] == baseline["interventions"]
            cut = altered["interventions"][-1]
            assert cut["kind"] == ("circuit" if condition == "travel" else "receptors")
            assert cut["tick"] == 0 and not cut["enabled"]
            assert cut["channels"] == [condition]
    for index, name in [(-1, "intact"), (32, "nest"), (0, "unknown")]:
        with pytest.raises(ValueError):
            scenario(index, name)


@pytest.mark.parametrize("size", [1, 3, 5, 7, 32])
def test_identical_reduction_across_worker_indices(size):
    rng = np.random.default_rng(413)
    row = rng.normal(size=(1, 44))
    for weights in (rng.normal(size=(44, 6)), rng.normal(size=44)):
        values = np.repeat(row, size, axis=0)
        expected = np.repeat(row @ weights, size, axis=0)
        np.testing.assert_array_equal(private_product(values, weights), expected)


def test_trial_speed_variation_reaches_neural_actuators():
    # Equal inputs give identical commands. Only the physical motor scale
    # should affect the free forward speed after acceleration.
    worlds = [trial(23000 + i, i)[0] for i in range(8)]
    speeds = []
    for world in worlds:
        command = np.array([[0.4, 0, 0, 0, 0, 0]])
        for _ in range(14):
            world.step(command)
        speed = float(world.observe()[0, Sense.SELF_SPEED])
        assert speed == pytest.approx(0.4 * world.physics["max_speed"])
        speeds.append(speed)
    assert np.ptp(speeds) > 1


def test_retention_and_history_isolation(graph, backend):
    net = Compass(graph, [17, 5, 6], 0.01, backend=backend, noise=0, threads=3)
    p = net.ports
    obs = np.zeros((3, len(SENSE)))
    obs[:, Sense.SELF_SPEED] = 15
    obs[1, Sense.SELF_YAW] = 2.8
    for _ in range(50):
        actions, drives, rates, _ = net.advance(obs)
        for x in (actions, drives, rates):
            np.testing.assert_array_equal(x[0], x[2])
    obs.fill(0)
    for _ in range(60):
        _, _, rates, _ = net.advance(obs)
    epg = rates[:, p.groups["EPG"]] @ p.decode
    np.testing.assert_allclose(np.arctan2(epg[:, 1], epg[:, 0]), [0, 1.4, 0], atol=0.05)
    meta, arrays = net.snapshot()
    assert np.linalg.norm(arrays["distance"][0] - arrays["distance"][1]) > 1e-3
    for name in ("distance", "compass_trace", "preceding"):
        np.testing.assert_array_equal(arrays[name][0], arrays[name][2])
    np.testing.assert_array_equal(arrays["neural"][:, 0], arrays["neural"][:, 2])
    # All fields of a failed restore must remain unchanged.
    for name in (
        "distance",
        "pressure",
        "stretch_history",
        "compass_trace",
        "preceding",
        "circuit_mask",
    ):
        bad = arrays[name].copy()
        bad.flat[0] = np.nan
        with pytest.raises(ValueError, match="compass"):
            net.restore(meta, {**arrays, name: bad})
    after, values = net.snapshot()
    assert after == meta
    for key in arrays:
        np.testing.assert_array_equal(values[key], arrays[key])


def test_permuted_inputs_and_noise_are_private(graph, backend):
    ids = np.array([4, 8, 11, 26, 54])
    perm = np.array([2, 0, 3, 4, 1])
    nets = [Compass(graph, x, 0.01, backend=backend, threads=3, seed=187) for x in (ids, ids[perm])]
    data = np.random.default_rng(413).uniform(0, 1, (len(ids), len(SENSE)))
    for _ in range(26):
        a, b = nets[0].advance(data), nets[1].advance(data[perm])
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x[perm], y)
    (_, original), (_, reordered) = [net.snapshot() for net in nets]
    np.testing.assert_array_equal(original["neural"][:, perm], reordered["neural"])
    for key in ("compass_trace", "distance", "stretch_history", "pressure", "wander"):
        np.testing.assert_array_equal(original[key][perm], reordered[key])


def test_selective_interventions_and_motor_silence(graph, backend):
    net = Compass(graph, [0, 1], 0.01, backend=backend, threads=3, noise=0)
    obs = np.zeros((2, len(SENSE)))
    obs[:, Sense.SELF_SPEED] = 16
    obs[1, Sense.SELF_YAW] = 2
    for _ in range(45):
        net.advance(obs)
    before = net.snapshot()
    obs[:, Sense.STRETCH] = 1
    obs[:, Sense.SELF_SPEED] = 0
    obs[:, Sense.SELF_YAW] = 0
    reference = np.array([net.advance(obs)[0] for _ in range(42)])
    net.restore(*before)
    net.intervene("circuit", enabled=False, channels=["travel"])
    muted = np.array([net.advance(obs)[0] for _ in range(42)])
    assert abs(reference[-1, 1, 1] - muted[-1, 1, 1]) > 0.1
    assert np.max(abs(muted[-1, :, 1])) < 0.1
    assert not net.snapshot()[1]["distance"].any()
    net.intervene("motor", enabled=False)
    obs[:, Sense.FOOD] = 1
    for _ in range(8):
        u, _, y, _ = net.advance(obs)
        assert np.any(y)
        np.testing.assert_array_equal(u, np.zeros((2, len(ACT))))
    with pytest.raises(ValueError):
        net.intervene("circuit", channels=["invalid"], enabled=True)


def test_checkpoint_and_fork_slow_states(tmp_path, backend, graph):
    spec = deepcopy(demonstration())
    spec["interventions"] += [
        dict(tick=23, kind="circuit", enabled=False, channels=["yaw"]),
        dict(tick=45, kind="circuit", enabled=True, channels=["yaw"]),
    ]
    exp = Experiment(spec, backend=backend, threads=3)
    exp.advance(37)
    path = tmp_path / "pause.npz"
    exp.save(path)
    a = exp.advance(41)
    ref = exp.neural.snapshot()
    other = Experiment(spec, backend=backend, threads=3)
    other.load(path)
    b = other.advance(41)
    for x, y in [
        (a.events, b.events),
        (a.frames, b.frames),
        *[(a.neural[k], b.neural[k]) for k in a.neural],
    ]:
        np.testing.assert_array_equal(x, y)
    meta, arrays = other.neural.snapshot()
    assert meta == ref[0]
    for key in arrays:
        np.testing.assert_array_equal(ref[1][key], arrays[key])
    spec["interventions"].append(dict(tick=38, kind="circuit", enabled=False, channels=["travel"]))
    fork = Experiment(spec, backend=backend, threads=3)
    fork.load(path, fork=True)
    fork.advance(41)
    assert not fork.neural.snapshot()[1]["distance"].any()
    assert np.any(arrays["distance"])


def test_compass_step_against_reference(graph, backend):
    state = np.array([[0.4, 0.8, 0.2, 0.3, 0.2, 0.4, 0, 0, 1, 0.9, 0.1, 0.2, 12, -2.5, 0, 0]])
    ref = Compass(graph, [1], 0.01, backend="reference")
    expected = [ref.advance(state) for _ in range(7)]
    for target in {"cpu", backend}:
        network = Compass(graph, [1], 0.01, backend=target, threads=3)
        for step in expected:
            for a, b in zip(step, network.advance(state), strict=True):
                np.testing.assert_allclose(a, b, rtol=0, atol=2e-5)
        np.testing.assert_allclose(
            ref.snapshot()[1]["neural"], network.snapshot()[1]["neural"], rtol=0, atol=2e-5
        )
