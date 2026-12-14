"""World release gates use physical outcomes, independently calculated mass and exact state."""

from __future__ import annotations

import math

import numpy as np
import pytest

from colony.world import ACT, SENSE, E, F, Feeder, Kind, Nest, Sense, Worker, World
from colony.world.arenas import corridor, fork, score_fork
from colony.world.evaluation import tracking_windows


def actions(n=1, **settings):
    a = np.zeros((n, len(ACT)))
    for k, value in settings.items():
        a[:, ACT.index(k)] = value
    return a


def equal_state(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal_state(a[key], b[key])
    elif isinstance(a, (np.ndarray, list)):
        np.testing.assert_array_equal(a, b)
    else:
        assert a == b


def test_observation_is_local_and_copied():
    w = World([Worker(1, 8, 9), Worker(0, 22, 10)], feeders=[Feeder(17, 8, 9)])
    first = w.observe()
    assert first.shape == (2, len(SENSE))
    assert not set(("x", "y", "angle", "stock", "source", "role", "target", "id")) & set(SENSE)
    assert first[1, Sense.TASTE] == 1 and first[0, Sense.TASTE] == 0
    w.intervene("replace", source=17, volume=1.0, concentration=0.33)
    np.testing.assert_array_equal(first[0], w.observe()[0])
    assert w.observe()[1, Sense.TASTE] == pytest.approx(0.33)
    first[:] = 99
    assert np.max(w.observe()) < 2
    out = w.step(actions(2, drink=1))
    assert out.frames[0, 0, F.INTAKE] == 0 and out.frames[0, 1, F.INTAKE] > 0
    np.testing.assert_allclose(w.ledger()["lost"], [1, 1])


def test_simultaneous_deposit_visible_only_next_tick():
    w = World(
        [Worker(1, 10, 10), Worker(2, 7.8, 8.9)], physics={"mark_rate": 1e4, "mark_mass": 0.7}
    )
    before = w.observe()
    b = w.step(actions(2, mark=[1, 0]))
    assert before[1, Sense.TRAIL_L] == b.frames[0, 1, F.TRAIL_L] == 0
    assert w.observe()[1, Sense.TRAIL_L] > 0
    np.testing.assert_allclose(w.field().sum(), 0.7)
    assert len(b.events) == 1 and b.events[0, E.WORKER] == 1 and b.events[0, E.KIND] == Kind.DEPOSIT


@pytest.mark.parametrize("dx", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("D", [0.0, 6.0])
def test_walls_block_transport_sampling_and_touch(dx, D):
    w = World(
        [Worker(1, 8.8, 5.25)],
        walls=[(10, 0, 10, 10)],
        physics=dict(
            width=20, height=10, diffusion=D, dt=0.1, cell=dx, half_life=0, forward=3.0, lateral=0.0
        ),
    )
    w.intervene("stroke", start=[10.02, 2], end=[10.02, 8], mass=11.0)
    assert w.concentration(9.9999, 5) == 0 and w.observe()[0, Sense.TRAIL_L] == 0
    assert w.observe()[0, Sense.WALL_L] > 0
    assert w.concentration(10.01, 5) > 0
    for _ in range(35):
        w.step(actions())
    assert np.all(w.field()[:, : int(10 / dx)] == 0)
    assert np.min(w.field()) >= 0
    assert np.sum(w.field()) * dx**2 == pytest.approx(11)
    assert w.ledger()["signal"] == pytest.approx(11)
    check = w.snapshot()
    with pytest.raises(ValueError):
        w.intervene("stroke", start=[9, 4], end=[11, 4], mass=10.0)
    equal_state(w.snapshot(), check)


def test_diagonal_wall_through_grid_centres():
    w = World(
        [Worker(1, 7, 2)],
        physics=dict(width=10, height=10, diffusion=5, dt=0.1, half_life=0),
        walls=[(0, 0, 10, 10)],
    )
    w.intervene("stroke", start=[2.5, 2], end=[3, 2], mass=3.0)
    for _ in range(40):
        w.step(actions())
    f = w.field()
    assert np.sum(np.tril(f)) == 0
    assert np.sum(f) == pytest.approx(3.0)
    assert w.concentration(5, 5.01) == 0


@pytest.mark.parametrize("dt", [0.01, 0.05, 0.1])
def test_surface_decay_and_normalized_edge_footprint(dt):
    w = World([Worker(1, 2, 2)], physics=dict(width=12, height=12, half_life=2, dt=dt))
    w.intervene("stroke", start=[0, 0], end=[0, 0], mass=7.0)
    assert w.field()[0, 0] == 7
    for _ in range(round(2 / dt)):
        w.step(actions())
    assert w.concentration(0.25, 0.25) == pytest.approx(3.5)
    assert w.ledger()["evaporated"] == pytest.approx(3.5)
    # Repeated observation must not change lazy timestamps.
    before = w.snapshot()
    w.observe()
    w.field()
    w.ledger()
    equal_state(w.snapshot(), before)
    w.intervene("clear")
    assert w.field().sum() == 0
    assert w.ledger()["erased"] == pytest.approx(3.5)


def test_sweep_fast_motion_no_tunneling():
    w = World(
        [Worker(1, 4, 10)],
        walls=[(10, 0, 10, 20)],
        physics=dict(width=20, height=20, dt=0.2, max_speed=100, acceleration=2000, mark_rate=1e5),
    )
    result = w.step(actions(thrust=1, mark=1))
    assert result.frames[0, 0, F.WALL]
    assert w.state()[0, 1] == pytest.approx(9.35)
    assert np.all(np.sum(w.field(), axis=0)[4:9] > 0)
    assert np.sum(w.field()[:, 10:]) == 0
    assert w.ledger()["signal"] == pytest.approx(1.0)


def test_swept_bodies_do_not_exchange_places_or_transact_through_wall():
    physics = dict(width=20, height=20, dt=0.2, max_speed=100, acceleration=2000)
    w = World([Worker(1, 4, 10), Worker(0, 16, 10, math.pi)], physics=physics)
    for _ in range(5):
        d = w.step(actions(2, thrust=1))
        assert np.all(d.frames[0, :, F.COLLISION])
        assert w.state()[0, 1] - w.state()[1, 1] >= 1.3 - 1e-8
    split = World(
        [Worker(0, 9.3, 10, volume=0.2, concentration=1), Worker(1, 10.7, 10)],
        walls=[(10, 0, 10, 20)],
        physics=physics,
        feeders=[Feeder(2, 9, 10)],
    )
    assert split.observe()[1, Sense.FOOD] == 0
    assert np.all(split.observe()[:, [Sense.PEER_L, Sense.PEER_R]] == 0)
    split.step(actions(2, release=[1, 0], accept=[0, 1]))
    assert split.state()[1, 4] == 0


def test_fixed_step_convergence_and_motion_bounds():
    def follow(dt):
        w = World([Worker(5, 60, 40)], physics={"dt": dt})
        u = actions(thrust=0.42, turn=0.15)
        for _ in range(round(2 / dt)):
            w.step(u)
        return w.state()[0, 1:3]

    x, y, z = map(follow, (0.02, 0.01, 0.005))
    assert np.linalg.norm(y - z) < 0.3
    assert np.linalg.norm(y - z) <= np.linalg.norm(x - z) + 1e-8
    single = World([Worker(1, 30, 30)])
    single.step(actions(thrust=1, turn=-1))
    assert single.state()[0, 6] == pytest.approx(1.8)
    assert single.state()[0, 8] == -9


def test_crop_stock_mixed_unload_refill_and_consume():
    w = World(
        [Worker(4, 4, 4, capacity=0.25, volume=0.1, concentration=2)],
        feeders=[Feeder(9, 4, 4, volume=0.3, concentration=0.5, refill=True)],
        nest=Nest(4, 4, 2, 0.2),
        physics={"intake_rate": 2.0, "store_rate": 3.0, "dt": 0.1},
    )
    w.step(actions(drink=1, release=1))
    balance = w.ledger()
    np.testing.assert_allclose(balance["crops"], [0.25, 0.275])
    np.testing.assert_allclose(balance["added"], [0.15, 0.075])
    np.testing.assert_allclose(balance["stored"], [0, 0])
    np.testing.assert_allclose(balance["sources"], [0.3, 0.15])
    w.step(actions(release=1))
    w.intervene("consume", volume=0.06)
    balance = w.ledger()
    np.testing.assert_allclose(balance["stored"], [0.14, 0.154])
    np.testing.assert_allclose(balance["consumed"], [0.06, 0.066])
    np.testing.assert_allclose(balance["crops"], [0.05, 0.055])
    w.intervene("refill", source=9, volume=0.1, concentration=1.5)
    np.testing.assert_allclose(w.ledger()["sources"], [0.4, 0.30])
    assert w.observe()[0, Sense.TASTE] == pytest.approx(0.75)


def test_slot_lottery_exhaustion_and_permutation():
    pop = [Worker(2, 5, 5), Worker(1, 5, 7)]
    food = [Feeder(7, 5, 6, slots=1, volume=0.05, concentration=1)]
    winners = []
    for seed in range(100):

        def trial(rows, seed=seed):
            w = World(rows, feeders=food, physics={"seed": seed, "intake_rate": 0.4, "dt": 0.1})
            batches = [w.step(actions(2, drink=1)) for _ in range(3)]
            drinks = np.vstack([b.events for b in batches])
            ids = drinks[drinks[:, E.KIND] == Kind.DRINK, E.WORKER]
            assert len(ids) == 2 and ids[0] == ids[1]
            assert w.ledger()["crops"] == pytest.approx([0.05, 0.05])
            assert w.ledger()["sources"] == [0.0, 0.0]
            return w.snapshot(), ids[0]

        a, winner = trial(pop)
        b, _ = trial(pop[::-1])
        equal_state(a, b)
        winners.append(winner)
    assert 32 <= winners.count(2) <= 68


def test_transfer_limited_by_contact_receiver_and_single_transaction():
    w = World(
        [
            Worker(0, 5, 5, volume=0.2, concentration=0.4),
            Worker(1, 6.5, 5, volume=0.19, capacity=0.2),
            Worker(2, 5, 6.5, volume=0.19, capacity=0.2),
        ],
        physics={"transfer_rate": 2},
    )
    events = w.step(actions(3, release=[1, 0, 0], accept=[0, 1, 1])).events
    transfers = events[events[:, E.KIND] == Kind.TRANSFER]
    assert len(transfers) == 1
    assert transfers[0, E.VOLUME] == pytest.approx(0.01)
    assert transfers[0, E.SUGAR] == pytest.approx(0.004)
    assert w.state()[0, 4] == pytest.approx(0.19)
    assert w.ledger()["crops"] == pytest.approx([0.58, 0.08])


def test_partial_tick_contact_bounds_intake():
    w = World(
        [Worker(1, 6.64, 5)],
        feeders=[Feeder(7, 5, 5, radius=1)],
        physics={"dt": 0.1, "intake_rate": 1},
    )
    w.step(actions(thrust=1, drink=1))
    assert 0 < w.ledger()["crops"][0] < 0.1
    assert w.observe()[0, Sense.FOOD] == 0


def test_step_rejects_bad_actions_before_mutation():
    w = World([Worker(1, 10, 10)])
    snap = w.snapshot()
    for a in (
        np.zeros((1, 5)),
        actions(thrust=1.1),
        actions(drink=-1),
        actions(mark=np.nan),
        actions(turn=-1.1),
    ):
        with pytest.raises(ValueError):
            w.step(a)
        equal_state(snap, w.snapshot())
    with pytest.raises(ValueError):
        w.intervene("refill", source=77, volume=1, concentration=1)
    equal_state(snap, w.snapshot())


@pytest.mark.parametrize(
    "changes",
    [
        {"physics": {"cell": 7.0}},
        {"physics": {"dt": 0.0}},
        {"physics": {"half_life": -1.0}},
        {"physics": {"mark_mass": -1}},
        {"physics": {"touch": float("inf")}},
        {"physics": {"diffusion": -1}},
        {"physics": {"contact": 0.5}},
        {"physics": {"global_steering": 1}},
        {"walls": [[5.0, 5.0, 5.0, 5.0]]},
        {"walls": [[0.0, 10.0, 20.0, 10.0]]},
        {"baseline": {"edge_tau": 0}},
        {"feeders": [Feeder(1, 12, 10, volume=-1)]},
        {"nest": Nest(1, 1, 1, capacity=0.2, volume=0.5)},
        {"workers": [Worker(0, 6, 6), Worker(0, 9, 9)]},
        {"workers": [Worker(1, 6, 6), Worker(0, 6, 6)]},
        {"workers": [Worker(1, 6, 6, volume=1)]},
        {"workers": [Worker(1, 0.1, 10)]},
    ],
)
def test_bad_world_parameters(changes):
    kw = dict(workers=[Worker(0, 10, 10)])
    kw.update(changes)
    with pytest.raises(ValueError):
        World(**kw)


def test_checkpoint_exact_pending_noise_mark_and_slot(tmp_path):
    shape = {"width": 30, "height": 30, "seed": 1523, "mark_rate": 15, "half_life": 10}

    def world(seed=1523):
        return World(
            [Worker(3, 14, 9, volume=0.2, concentration=0.3), Worker(13, 20, 20)],
            feeders=[Feeder(4, 20, 20)],
            physics={**shape, "seed": seed},
            baseline={"edge_gain": 12},
        )

    w = world()
    w.comparison(256)
    w.intervene("chemical", enabled=False)
    w.save(tmp_path / "world.npz")
    original = w.comparison(347)
    check = w.snapshot()
    other = world()
    other.load(tmp_path / "world.npz")
    assert other.ticks == 256
    resumed = other.comparison(347)
    np.testing.assert_array_equal(original.frames, resumed.frames)
    np.testing.assert_array_equal(original.events, resumed.events)
    equal_state(check, other.snapshot())
    with pytest.raises(ValueError, match="Checkpoint"):
        world(1).load(tmp_path / "world.npz")
    bad = other.snapshot()
    bad["bodies"][0][4] += 0.001
    with pytest.raises((ValueError, RuntimeError)):
        other.restore(bad)
    equal_state(check, other.snapshot())
    bad = other.snapshot()
    bad["times"][0, 0] = 9999
    with pytest.raises(ValueError):
        other.restore(bad)
    equal_state(check, other.snapshot())


def test_worker_permutation_and_observer_frequency_are_immaterial():
    bodies = [
        Worker(
            i,
            10 + (i % 4) * 1.8,
            10 + (i // 4) * 1.8,
            angle=i * 0.1,
            volume=0.11,
            concentration=0.6,
        )
        for i in range(24)
    ]
    base = World(bodies, physics={"seed": 493})
    shuffled = World(bodies[::-1], physics={"seed": 493})
    assert base.id == shuffled.id
    slow = base.comparison(200, stride=1)
    fast = shuffled.comparison(200, stride=10)
    np.testing.assert_array_equal(slow.frames[9::10], fast.frames)
    np.testing.assert_array_equal(slow.events, fast.events)
    equal_state(base.snapshot(), shuffled.snapshot())
    # Pairwise exclusion at every recorded boundary.
    xy = slow.frames[:, :, [F.X, F.Y]]
    sep = np.linalg.norm(xy[:, :, None, :] - xy[:, None, :, :], axis=-1)
    assert np.min(sep + 100 * np.eye(len(bodies))) >= 1.3 - 1e-8


def test_isolated_worker_unaffected_by_remote_rotation():
    workers = [Worker(12, 10, 10), Worker(4, 100, 10)]
    a = World(workers, walls=[(50, 0, 50, 80)])
    b = World(workers, walls=[(50, 0, 50, 80)])
    b.intervene("rotate", worker=4, radians=1.0)
    u = a.comparison(600).frames
    v = b.comparison(600).frames
    np.testing.assert_array_equal(u[:, 1], v[:, 1])
    assert not np.array_equal(u[:, 0], v[:, 0])


@pytest.mark.parametrize("kind", ["asymmetric", "symmetric30", "symmetric60"])
def test_coupled_mirror(kind):
    first = fork(1133, kind, side=1, twin=True, baseline={"edge_gain": 10.0})
    second = fork(1133, kind, side=-1, twin=True, baseline={"edge_gain": 10.0})
    a = first.comparison(295).frames
    b = second.comparison(295).frames
    np.testing.assert_allclose(a[:, 0, F.X], b[:, 0, F.X], atol=1e-8, rtol=0.0)
    np.testing.assert_allclose(a[:, 0, F.Y], 80 - b[:, 0, F.Y], atol=1e-8, rtol=0.0)
    np.testing.assert_allclose(a[:, 0, F.TURN], -b[:, 0, F.TURN], atol=1e-8, rtol=0.0)
    assert score_fork(a, kind, 1) == score_fork(b, kind, -1)


def test_contrast_maintains_sign_loses_weak_trail_and_can_reverse():
    def command(left, right):
        w = World(
            [Worker(3, 10.5, 10.5)],
            physics={"lateral": 2, "forward": 2},
            baseline={"noise": 0.0, "reversal_rate": 0.0, "pause_rate": 0.0, "trail_gain": 3},
        )
        for y, level in [(12.5, left), (8.5, right)]:
            w.intervene("stroke", start=[12.5, y], end=[12.5, y], mass=level)
        f = w.comparison().frames[0, 0]
        expected = 3 * (f[F.TRAIL_L] - f[F.TRAIL_R]) / (0.1 + f[F.TRAIL_L] + f[F.TRAIL_R]) / 9.0
        assert f[F.TURN] == pytest.approx(expected)
        return f[F.TURN]

    assert command(0.0, 0.0) == 0.0
    assert 0 < command(0.002, 0.001) < command(2.0, 1.0) < command(20.0, 10.0)
    assert command(2.0, 1.0) == pytest.approx(-command(1.0, 2.0))


def test_no_chemical_control_and_sensing():
    a, b = [corridor(122, s, False) for s in (-1, 1)]
    assert not np.array_equal(a.field(), b.field())
    np.testing.assert_array_equal(a.comparison(400).frames, b.comparison(400).frames)


def test_tracking_filters_analytic_path():
    t = np.arange(121) * 0.01
    x = np.stack((50 + 20 * t, np.full_like(t, 90.0)), axis=1)
    result = tracking_windows(x, 0.01, [200, 100])
    np.testing.assert_allclose(result["speed_mm_s"], [20] * 3)
    np.testing.assert_allclose(result["turn_deg"], [0] * 2)
    assert tracking_windows(x, 0.01, [60, 90])["speed_mm_s"].size == 0
    x[:, 1] = 4.0
    assert tracking_windows(x, 0.01, [60, 90])["edge_mm_s"].size == 3


def test_condition_overrides_full_defaults():
    from colony.world.model import defaults

    physics, tuning = defaults()
    off = corridor(42, 1, False, tuning, physics)
    assert not off.physics["chemical"]
    assert off.physics["seed"] == 42
    assert off.physics["mark_rate"] == 0
    assert off.field().max() > 0
    assert not np.any(off.comparison(300).frames[:, :, [F.TRAIL_L, F.TRAIL_R]])
    for premarked in [False, True]:
        w = fork(42, loaded=True, marked=premarked, baseline=tuning, physics=physics)
        trace = w.comparison(400).frames
        assert w.ledger()["deposited"] == 0
        np.testing.assert_allclose(
            trace[:, :, [F.TRAIL_L, F.TRAIL_R]], float(premarked), atol=1e-10
        )


@pytest.mark.parametrize("depth", [2, 4, 12])
@pytest.mark.parametrize("sign", [1, -1])
def test_wall_stack_slides_without_losing_tangential_motion(depth, sign):
    # All bodies have the same allowed tangential velocity. The bottom
    # worker bears the pressure of the stack, which cannot erase that velocity.
    heading = -math.pi / 4 if sign == 1 else -3 * math.pi / 4
    bodies = [Worker(i, 50, 0.65 + 1.3 * i, heading) for i in range(depth)]
    w = World(bodies)
    solo = World(bodies[:1])
    u = actions(depth, thrust=1)
    for _ in range(100):
        w.step(u)
        solo.step(u[:1])
        positions = w.state()[:, 1:3]
        assert positions[0, 1] >= 0.65 - 1e-9
        assert np.all(np.diff(positions[:, 1]) >= 1.3 - 1e-9)
    assert sign * (solo.state()[0, 1] - 50) > 25
    np.testing.assert_allclose(w.state()[:, 1], solo.state()[0, 1], atol=1e-8, rtol=0)


def test_packed_cluster_against_corner_and_untouched_remote_worker():
    ids = list(range(49))
    dense = [Worker(i, 0.65 + 1.3 * (i % 7), 0.65 + 1.3 * (i // 7), math.pi * 1.25) for i in ids]
    remote = Worker(51, 65, 30)
    whole = World([*dense, remote])
    other = World([remote])
    rng = np.random.default_rng(625)
    u = actions(len(ids) + 1, thrust=1)
    for t in range(300):
        if t % 18 == 0:
            u[:, 1] = rng.uniform(-1, 1, len(u))
        whole.step(u)
        other.step(u[-1:])
        xy = whole.state()[:, 1:3]
        assert np.min(xy) >= 0.65 - 1e-8
        delta = xy[:, None, :] - xy[None, :, :]
        gaps = np.linalg.norm(delta, axis=2)
        np.fill_diagonal(gaps, 5)
        assert np.min(gaps) >= 1.3 - 1e-8
        np.testing.assert_array_equal(whole.state()[-1], other.state()[0])
    whole.restore(whole.snapshot())
