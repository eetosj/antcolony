"""Lightweight tests for graph identity, neural isolation and sensor controls."""

import shutil

import numpy as np
import pytest
from connectome import build_csr, filter_pairs, graph_stats
from cpu_bench import build, permute, reachable
from rates import reference, weights
from trail import contrast, fit, run, scramble


def toy():
    post = np.array([1, 1, 1, 2, 2, 3, 3])
    pre = np.array([0, 0, 1, 0, 1, 0, 1])
    counts = np.array([3, 3, 4, 6, 4, 6, 4])
    return build_csr(post, pre, counts, 5)


def test_orientation_aggregation_self_and_isolates():
    graph = toy()
    assert graph[1, 0] == 6 and graph[0, 1] == 0
    assert graph.nnz == 6 and graph.sum() == 30
    assert graph_stats(graph)["connected"] == 4
    assert graph_stats(graph)["self_synapses"] == 4
    assert filter_pairs(graph, 5).sum() == 18
    assert graph.nnz == 6
    assert reachable(graph, np.array([1, 0, 0, 0, 0], bool)) == {
        "cells_reached": 4,
        "pairs_reached": 6,
    }


def test_invalid_counts():
    with pytest.raises(ValueError):
        build_csr(np.array([1]), np.array([0]), np.array([-2]), 2)


def test_full_graph_update_direction_private_state_and_contraction():
    matrix = weights(toy(), np.array(["acetylcholine", "gaba", "", "", ""]))
    assert matrix[1, 0] == np.float32(0.6) and matrix[1, 1] == np.float32(-0.4)
    x = np.zeros((5, 3), np.float32)
    drive = np.zeros_like(x)
    drive[0, [0, 2]] = 1
    y = reference(matrix, x, drive)
    assert y[1, 0] == 0
    z = reference(matrix, y, drive)
    assert z[1, 0] > 0
    assert np.count_nonzero(z[:, 1]) == 0
    np.testing.assert_array_equal(z[:, 0], z[:, 2])
    ix = [2, 0, 1]
    np.testing.assert_array_equal(reference(matrix, y[:, ix], drive[:, ix]), z[:, ix])
    assert np.abs(z - y).max() <= 0.95 * np.abs(y - x).max() + 1e-6


def test_rewire_conserves_both_strengths():
    a = toy()
    randomized, _ = scramble(a, np.array(["acetylcholine", "gaba", "", "", ""]), 72)
    for axis in (0, 1):
        np.testing.assert_array_equal(a.sum(axis=axis), randomized.sum(axis=axis))


@pytest.mark.skipif(not shutil.which("g++"), reason="C++ compiler unavailable")
@pytest.mark.parametrize("width", [1, 8, 32, 50, 64])
def test_cpu_kernel_after_relabel(width):
    a = weights(toy(), np.array(["acetylcholine", "gaba", "", "", ""]))
    order = np.array([3, 4, 1, 2, 0])
    relabeled = permute(a, order)
    fn = build()
    rng = np.random.default_rng(width)
    x = rng.random((5, width), dtype=np.float32)
    u = rng.random(x.shape, dtype=np.float32)
    check = reference(a, x, u)
    y = np.zeros_like(x)
    assert (
        fn(5, width, 2, relabeled.indptr, relabeled.indices, relabeled.data, x[order], u[order], y)
        == 0
    )
    np.testing.assert_allclose(check[order], y, atol=2e-6, rtol=0)


def test_inputs_are_local_and_fit_handles_quiet_channel():
    values = np.array([[0, 0], [1, 1], [1, 0], [0, 1]])
    np.testing.assert_allclose(contrast(values), [0, 0, 1 / 1.1, -1 / 1.1])
    assert np.isfinite(fit(np.zeros((4, 2)), contrast(values))).all()
    assert run(None, "direct")["successes"] == 32
