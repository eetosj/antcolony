"""Independent, fixed-step reference for the event solver. No data downloads."""

import shutil

import numpy as np
import pytest
import scipy.sparse as sp
from spike_replay import Solver, build


@pytest.fixture(scope="module")
def cpp():
    if not shutil.which("g++"):
        pytest.skip("Optional C++ compiler is missing")
    return build()


def fixed_step(matrix, clamped, forced, ticks):
    n = len(matrix)
    mask = np.zeros(n, bool)
    mask[clamped] = True
    spikes = np.zeros((ticks, n), bool)
    spikes[forced] = True
    v, g = np.zeros(n), np.zeros(n)
    v_coeff, g_coeff = np.exp(-0.1 / 20), np.exp(-0.1 / 5)
    refractory = np.zeros(n, int)
    for t in range(ticks):
        v = v * v_coeff + g * ((v_coeff - g_coeff) / 3)
        g *= g_coeff
        fire = (v > 7) & (~mask)
        spikes[t] |= fire
        refractory[fire] = t + 22
        if t >= 18:
            g += 0.275 * (spikes[t - 18] @ matrix)
        v[(t < refractory) | mask] = 0
        g[(t < refractory) | mask] = 0
    spikes[:, mask] = False
    return np.argwhere(spikes)


@pytest.mark.parametrize("seed", range(16))
def test_solver_matches_fixed_steps(cpp, seed):
    rng = np.random.default_rng(seed)
    n = 21
    m = rng.integers(1, 300, (n, n), dtype=np.int32)
    m[rng.random((n, n)) < 0.8] = 0
    m[3:] *= rng.choice([-1, 1], (n - 3, 1))
    # A recurrent excitatory loop and simultaneous positive and negative arrivals
    m[0, 3] = 240
    m[3, 4] = 350
    m[4, 3] = 250
    m[2, 5] = -330
    m[1, 5] = 330
    ticks = 1000
    a = rng.random((ticks, 3)) < 0.015
    a[0] = True
    stim = np.where(a)
    driver = [0, 1, 2]
    oracle = fixed_step(m, driver, stim, ticks)
    solver = Solver(cpp, sp.csr_matrix(m), driver, ticks=ticks, capacity=n * ticks)
    t, i, _, _ = solver.run(*stim)
    assert len(oracle) > 0
    np.testing.assert_array_equal(np.array(sorted(zip(t, i))), oracle)


def test_solver_boundaries(cpp):
    matrix = sp.csr_matrix([[0, 500], [0, 0]], dtype=np.int32)
    solver = Solver(cpp, matrix, [0], ticks=100, capacity=1)
    assert len(solver.run([], [])[0]) == 0
    assert len(solver.run([99], [0])[0]) == 0
    with pytest.raises(ValueError):
        solver.run([-1], [0])
    with pytest.raises(ValueError):
        solver.run([1], [1])
    with pytest.raises(ValueError):
        solver.run([100], [0])
    with pytest.raises(OverflowError):
        solver.run([0, 60], [0, 0])
