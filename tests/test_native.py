"""Native conformance. The tiny topology is a numerical fixture only."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from colony import _native

BACKENDS = ["cpu"] + (["cuda"] if _native.cuda_available() else [])


def i32(values):
    return np.array(values, dtype=np.int32)


def f32(values):
    return np.array(values, dtype=np.float32)


def fixture(width, backend):
    # Feedforward, inhibitory, autapse, disconnected and empty rows.
    return _native.Batch(
        i32([0, 0, 1, 4, 4, 5]),
        i32([0, 0, 1, 2, 2]),
        f32([1, 0.2, -0.5, 0.3, 1]),
        width,
        i32([0, 2]),
        i32([4, 3, 1, 0]),
        backend,
        1,
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("width", [1, 2, 3, 4, 8, 15, 16, 31, 32, 33, 50, 63, 64, 65, 129, 1000])
def test_directed_recurrence(backend, width):
    rng = np.random.default_rng(width)
    batch = fixture(width, backend)
    drive = f32(rng.uniform(-1, 1, (2, width)))
    x = f32(rng.uniform(-0.2, 0.2, (5, width)))
    if width > 1:
        drive[:, -1] = 0
        x[:, -1] = 0
    batch.restore(x, 23)
    for steps in (1, 3, 2):
        out = batch.step(drive, steps)
        for _ in range(steps):
            z = np.zeros_like(x)
            z[0] = drive[0]
            z[1] = 0.9 * x[0]
            z[2] = 0.9 * (0.2 * x[0] - 0.5 * x[1] + 0.3 * x[2]) + drive[1]
            z[4] = 0.9 * x[2]
            x = 0.5 * (x + np.tanh(z))
        ticks, actual = batch.snapshot()
        np.testing.assert_allclose(actual, x, rtol=0, atol=2e-6)
        np.testing.assert_array_equal(out, actual[[4, 3, 1, 0]])
        if width > 1:
            assert not actual[:, -1].any()
        assert ticks == batch.ticks
    assert ticks == 29
    batch.reset()
    assert batch.ticks == 0
    assert not batch.snapshot()[1].any()


@pytest.mark.parametrize("backend", BACKENDS)
def test_empty_graph_and_empty_channels(backend):
    batch = _native.Batch(i32([0, 0, 0]), i32([]), f32([]), 3, i32([]), i32([]), backend, 1)
    batch.restore(np.ones((2, 3), np.float32))
    result = batch.step(np.empty((0, 3), dtype=np.float32), 2)
    assert result.shape == (0, 3)
    np.testing.assert_array_equal(batch.snapshot()[1], 0.25)


@pytest.mark.parametrize(
    "bad",
    [
        dict(row=i32([0, 2, 1])),
        dict(row=i32([1, 1, 1])),
        dict(row=i32([0, 0, 2])),
        dict(row=i32([[0, 0, 1]])),
        dict(row=i32([])),
        dict(row=np.array([0, 0, 1], np.int64)),
        dict(pre=i32([-1])),
        dict(pre=i32([2])),
        dict(pre=i32([1, 0])),
        dict(w=f32([np.nan])),
        dict(w=f32([np.inf])),
        dict(w=np.array([1.0], np.float64)),
        dict(workers=0),
        dict(workers=2**30),
        dict(inputs=i32([-1])),
        dict(inputs=i32([1, 1])),
        dict(probes=i32([2])),
        dict(probes=i32([0, 0])),
        dict(backend="typo"),
        dict(threads=-1),
    ],
)
def test_reject_invalid_buffers(bad):
    args = dict(
        row=i32([0, 0, 1]),
        pre=i32([0]),
        w=f32([1]),
        workers=1,
        inputs=i32([0]),
        probes=i32([1]),
        backend="cpu",
        threads=1,
    )
    args.update(bad)
    with pytest.raises((ValueError, TypeError)):
        _native.Batch(*args.values())


def test_validation_precedes_mutation():
    batch = fixture(2, "cpu")
    u = np.ones((2, 2), np.float32)
    batch.step(u)
    ticks, state = batch.snapshot()
    for drive in (u[:1], u.T, u.ravel(), u.astype(np.float64), u * np.nan):
        with pytest.raises((TypeError, ValueError)):
            batch.step(drive)
    for bad in (state.T, state[:2], state + np.nan):
        with pytest.raises((TypeError, ValueError)):
            batch.restore(bad)
    with pytest.raises(ValueError):
        batch.step(u, 0)
    assert ticks == batch.ticks
    np.testing.assert_array_equal(batch.snapshot()[1], state)
    batch.restore(state, 2**64 - 1)
    with pytest.raises(ValueError, match="overflow"):
        batch.step(u)


@pytest.mark.parametrize("backend", BACKENDS)
def test_thread_handoff_and_replay(backend):
    batch = fixture(65, backend)
    u = np.ones((2, 65), np.float32)
    batch.step(u, 12)
    target = batch.snapshot()[1]
    batch.reset()
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda _: batch.step(u), range(12)))
    assert batch.ticks == 12
    np.testing.assert_array_equal(target, batch.snapshot()[1])


def test_explicit_cuda_cannot_silently_run_on_cpu():
    if _native.cuda_available():
        assert fixture(3, "cuda").info["backend"] == "cuda"
    else:
        with pytest.raises(RuntimeError):
            fixture(3, "cuda")
        assert fixture(3, "auto").info["backend"] == "cpu"
