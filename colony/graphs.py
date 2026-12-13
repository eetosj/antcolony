"""Reproducible whole-connectome packages for the native rate engine."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType

import numpy as np

from experiments.inputs import ROOT, SOURCES

HOME = ROOT / ".colony"
GRAPH_DIR = HOME / "graphs"
RELEASES = json.loads(Path(__file__).with_name("releases.json").read_text())
NAMES = {"male": "MaleCNS v1.0 minconf 0.5", "fafb": "FlyWire FAFB v783, labels v3.2.0"}
MODEL = "rate-fp32-v1"
SCHEMA = 1


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def identity(key):
    payload = dict(schema=SCHEMA, model=MODEL, release=key, **RELEASES[key])
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def manifest(key):
    release = RELEASES[key]
    return {
        "format": SCHEMA,
        "dataset": key,
        "release": NAMES[key],
        "id": identity(key),
        "inputs": {k: {"sha256": v.sha256, "url": v.url} for k, v in SOURCES[key].items()},
        "source_counts": release["expected"],
        "graph": release["graph"],
        "sha256": release["arrays"],
        "dtype_policy": "int64 source ids, int32 CSR and counts, float32 weights, Unicode labels",
        "layout": "128 METIS partitions, seed 12096, type within partition, order maps runtime rows to sorted source rows",
        "orientation": "postsynaptic row, presynaptic column, contacts summed by directed pair",
        "model": MODEL,
        "weights": "divide counts by incoming total, negative GABA, histamine and glutamate, positive otherwise",
        "credits": "docs/evidence.md",
    }


def check_shapes(arrays, n, e):
    for k, a in arrays.items():
        size = {"indptr": n + 1, "indices": e, "weights": e, "counts": e}.get(k, n)
        if a.shape != (size,) or not a.flags.c_contiguous:
            raise ValueError(f"{k} dimension mismatch")
        if k in {"indptr", "indices", "counts", "order"}:
            dtype_ok = a.dtype == np.int32
        elif k == "weights":
            dtype_ok = a.dtype == np.float32
        elif k == "ids":
            dtype_ok = a.dtype == np.int64
        else:
            dtype_ok = a.dtype.kind == "U"
        if not dtype_ok:
            raise ValueError(f"{k} dtype mismatch")


class Graph:
    """Verified immutable arrays in execution order. Indices always refer to this layout."""

    def __init__(self, key, root=GRAPH_DIR):
        if key not in RELEASES:
            raise ValueError(f"Unknown connectome {key}")
        self.key = key
        self.path = Path(root) / key
        path = self.path / "manifest.json"
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing. Prepare the {key} graph first.")
        self.manifest = json.loads(path.read_text())
        if self.manifest != manifest(key):
            raise ValueError(f"Unrecognized or changed {key} manifest")
        self.id = identity(key)
        self.n = RELEASES[key]["graph"]["neuron_slots"]
        self.pairs = RELEASES[key]["graph"]["pairs"]
        data = {}
        for name, expected in RELEASES[key]["arrays"].items():
            a = np.load(self.path / (name + ".npy"), mmap_mode="r", allow_pickle=False)
            if digest(a) != expected:
                raise ValueError(f"Digest mismatch for {key}/{name}")
            data[name] = a
        check_shapes(data, self.n, self.pairs)
        self.arrays = MappingProxyType(data)

    def select(self, cell, side=None):
        mask = self.arrays["cell"] == cell
        if side is not None:
            mask &= self.arrays["hemi"] == side
        return np.flatnonzero(mask).astype(np.int32)

    def row(self, source_id):
        if isinstance(source_id, (float, np.floating, bool)):
            raise ValueError("Use exact integer neuron IDs")
        hits = np.flatnonzero(self.arrays["ids"] == int(source_id))
        if hits.size != 1:
            raise KeyError(source_id)
        return int(hits[0])

    def matrix(self, field="weights"):
        from scipy.sparse import csr_matrix

        if field not in ("weights", "counts"):
            raise ValueError("Expected counts or weights")
        a = self.arrays
        return csr_matrix((a[field], a["indices"], a["indptr"]), shape=(self.n, self.n), copy=False)


def prepare(key, root=GRAPH_DIR, download=False):
    """Build from verified raw tables. Publish by atomic rename after all checks pass."""
    from experiments.connectome import graph_stats, labels_fafb, labels_male, read_edges
    from experiments.placement import partition
    from experiments.rates import weights

    root = Path(root)
    release = RELEASES[key]
    if (root / key).exists():
        return Graph(key, root)
    if {k: s.sha256 for k, s in SOURCES[key].items()} != release["inputs"]:
        raise ValueError("Pinned inputs no longer match the importer")
    paths = {k: s.path(download=download) for k, s in SOURCES[key].items()}
    table, meta = (labels_male if key == "male" else labels_fafb)(paths)
    ids = table["id"].to_numpy()
    if ids.dtype != np.int64 or not np.all(ids[1:] > ids[:-1]):
        raise ValueError("Expected strictly ordered signed 64-bit neuron IDs")
    counts, stats = read_edges(key, paths["edges"], ids)
    for record, expected in (
        ({**meta, **stats}, release["expected"]),
        (graph_stats(counts), release["graph"]),
    ):
        for name, value in expected.items():
            if record[name] != value:
                raise ValueError(f"Unexpected {key} {name} ({record[name]} vs {value})")
    info = {
        k: np.array([v or "" for v in table[k].to_pylist()], dtype=str)
        for k in ("cell", "sc", "category", "hemi", "nt", "label")
    }
    order, _, _ = partition(counts, info)
    if not np.array_equal(np.sort(order), np.arange(len(ids))):
        raise ValueError("Invalid graph permutation")
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    placed = counts[order, :]
    # Remap columns without resorting, preserving the original row summation order.
    arr = {
        "ids": ids[order],
        "order": order,
        "counts": placed.data,
        "indices": inverse[placed.indices],
        "indptr": placed.indptr,
        "weights": weights(counts, info["nt"])[order, :].data,
        **{k: v[order] for k, v in info.items()},
    }
    check_shapes(arr, len(ids), counts.nnz)
    root.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / key
        folder.mkdir()
        for name, expected in release["arrays"].items():
            if digest(arr[name]) != expected:
                raise ValueError(f"Fresh import does not match pinned {key}/{name}")
            np.save(folder / (name + ".npy"), arr[name], allow_pickle=False)
        (folder / "manifest.json").write_text(
            json.dumps(manifest(key), indent=2, sort_keys=True) + "\n"
        )
        Graph(key, tmp)
        folder.rename(root / key)
    return Graph(key, root)
