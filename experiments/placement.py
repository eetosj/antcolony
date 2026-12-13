"""One-time graph partitioning for placement. Never discards directed contacts."""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import pymetis

if __package__:
    from .connectome import load
    from .inputs import COMPILED, RESULTS
else:
    from connectome import load
    from inputs import COMPILED, RESULTS


def partition(counts, info):
    # Symmetrize for placement only. Original CSR remains the simulation graph.
    undirected = counts.maximum(counts.T)
    undirected.setdiag(0)
    undirected.eliminate_zeros()
    undirected.sort_indices()
    dt = pymetis.zero_copy_dtype()
    adjacency = pymetis.CSRAdjacency(undirected.indptr.astype(dt), undirected.indices.astype(dt))
    cut, parts = pymetis.part_graph(128, adjacency=adjacency, options=pymetis.Options(seed=12096))
    order = np.lexsort(
        tuple(info[k] for k in ("hemi", "cell", "category", "sc")) + (np.asarray(parts),)
    ).astype(np.int32)
    assert np.array_equal(np.sort(order), np.arange(counts.shape[0]))
    return order, int(cut), int(undirected.nnz // 2)


def build_layout(dataset):
    t = time.perf_counter()
    counts, info = load(dataset)
    order, cut, edges = partition(counts, info)
    np.save(COMPILED / (dataset + "-order.npy"), order, allow_pickle=False)
    report = {
        "dataset": dataset,
        "seed": 12096,
        "parts": 128,
        "edge_cut": cut,
        "undirected_edges": edges,
        "seconds": time.perf_counter() - t,
        "sha256": hashlib.sha256(order.tobytes()).hexdigest(),
    }
    print(report, flush=True)
    (RESULTS / (dataset + "-placement.json")).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    for dataset in ["male", "fafb"]:
        build_layout(dataset)
