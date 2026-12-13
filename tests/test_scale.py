"""Optional real-data CUDA test for the last, partial tile of a large population."""

import numpy as np
import pytest

from colony import Brain, Graph, _native
from colony.graphs import GRAPH_DIR
from colony.protocols import Ports


@pytest.mark.skipif(not _native.cuda_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("key", ["male", "fafb"])
def test_large_population(key):
    if not (GRAPH_DIR / key / "manifest.json").is_file():
        pytest.skip("Run python -m colony prepare male fafb")
    graph = Graph(key)
    ports = Ports(graph)
    try:
        batch = Brain(graph, 1000, ports.inputs, ports.probes, backend="cuda")
    except RuntimeError as err:
        if "memory budget" in str(err):
            pytest.skip("Insufficient GPU memory for 1,000 workers")
        raise
    assert (batch.info["tiles"], batch.info["width"]) == (16, 64)
    rng = np.random.default_rng(42)
    u = rng.random((len(ports.inputs), 1000), dtype=np.float32)
    u[:, -1] = 0
    u[:, -2] = u[:, 0]
    readings = batch.step(u, 5)
    tick, state = batch.snapshot()
    del batch
    assert tick == 5
    np.testing.assert_array_equal(state[:, 0], state[:, -2])
    assert not state[:, -1].any()
    # Check every live state against a separate, single-tile execution.
    for start in range(0, 1000, 64):
        part = u[:, start : start + 64]
        small = Brain(graph, part.shape[1], ports.inputs, ports.probes, backend="cuda")
        expected = small.step(part, 5)
        np.testing.assert_array_equal(readings[:, start : start + 64], expected)
        np.testing.assert_array_equal(state[:, start : start + 64], small.snapshot()[1])
        del small
