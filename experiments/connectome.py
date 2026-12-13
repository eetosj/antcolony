"""Audit two public connectomes and build local, post-by-pre sparse matrices.

The archived numbers are graph measurements. Dynamics and signs belong in
separate experiments. No thresholding or self-edge removal is done on import.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.feather as pf
import scipy.sparse as sp

if __package__:
    from .inputs import CACHE, COMPILED, RESULTS, SOURCES
else:
    from inputs import CACHE, COMPILED, RESULTS, SOURCES


def labels_male(files):
    a = pf.read_table(
        files["labels"],
        columns=[
            "bodyId",
            "superclass",
            "status",
            "type",
            "somaSide",
            "rootSide",
            "class",
            "instance",
        ],
    )
    nt = pf.read_table(files["nt"], columns=["body", "consensus_nt"])
    with duckdb.connect(config={"threads": 3}) as con:
        con.register("a", a)
        con.register("nt", nt)
        # The paper's universe of 166,700 neurons is defined by a superclass.
        cells = con.sql("""
            SELECT bodyId AS id, a.type AS cell, a.class AS category, a.superclass AS sc,
                   coalesce(rootSide, somaSide) AS hemi, nt.consensus_nt AS nt,
                   a.instance AS label
            FROM a LEFT JOIN nt ON a.bodyId = nt.body
            WHERE a.superclass IS NOT NULL ORDER BY bodyId
        """).to_arrow_table()
        meta = {
            "annotation_rows": len(a),
            "rows_with_status_traced": con.sql(
                "select count(*) from a where status='Traced'"
            ).fetchall()[0][0],
            "selection": "annotations with non-null superclass",
        }
    return cells, meta


def labels_fafb(files):
    ids = np.sort(np.load(files["ids"], allow_pickle=False).astype(np.int64))
    labels = {}
    with open(files["labels"], encoding="utf-8") as f:
        for a in csv.DictReader(f, delimiter="\t"):
            rid = int(a["root_id"])
            if rid in labels:
                raise ValueError(f"Duplicated annotation for root {rid}")
            labels[rid] = (
                a["cell_type"],
                a["cell_class"],
                a["super_class"],
                {"left": "L", "right": "R"}.get(a["side"], ""),
                a["top_nt"],
                a["cell_type"],
            )
    id_set = set(ids)
    meta = {
        "annotation_rows": len(labels),
        "graph_ids_without_label_row": len(id_set - labels.keys()),
        "annotation_ids_outside_graph": len(labels.keys() - id_set),
        "selection": "proofread root IDs, left join v3.2.0 labels, top_nt for the stress test",
    }
    fields = ("cell", "category", "sc", "hemi", "nt", "label")
    values = zip(*(labels.get(rid, ("",) * len(fields)) for rid in ids))
    return pa.table({"id": ids, **dict(zip(fields, map(list, values)))}), meta


def build_csr(post, pre, weight, n):
    """Sum neuropil-split rows for each directed pair in integer arithmetic."""
    if len(weight) == 0 or np.min(weight) <= 0 or np.max(weight) >= 2**31:
        raise ValueError("Invalid synapse counts")
    matrix = sp.csr_matrix((weight.astype(np.int32), (post, pre)), shape=(n, n))
    matrix.sum_duplicates()
    matrix.sort_indices()
    if matrix.data.sum(dtype=np.int64) != weight.sum(dtype=np.int64) or matrix.data.min() <= 0:
        raise ValueError("Synapse count conservation failed")
    return matrix


def read_edges(dataset, path, ids):
    """Stream Arrow batches through two many-to-one joins. Keep int64 IDs exact."""
    mapping = pa.table({"id": ids, "ix": np.arange(len(ids), dtype=np.int32)})
    counters = {"rows_before_join": 0, "weight_before_join": 0}
    columns = (
        ["body_pre", "body_post", "weight"]
        if dataset == "male"
        else ["pre_pt_root_id", "post_pt_root_id", "syn_count"]
    )
    with pa.memory_map(str(path), "r") as source, duckdb.connect(config={"threads": 4}) as con:
        r = pa.ipc.open_file(source)
        schema = pa.schema([r.schema.field(c) for c in columns])

        def batches():
            for i in range(r.num_record_batches):
                b = r.get_batch(i).select(columns)
                if any(col.null_count for col in b.columns):
                    raise ValueError("Null endpoint or weight")
                counters["rows_before_join"] += b.num_rows
                counters["weight_before_join"] += int(b.column(2).to_numpy().sum(dtype=np.int64))
                yield b

        reader = pa.RecordBatchReader.from_batches(schema, batches())
        con.register("edges", reader)
        con.register("ids", mapping)
        con.execute("SET memory_limit='1400MB'")
        con.execute("SET temp_directory = ?", [str(CACHE / "spill")])
        pre, post, weight = columns
        rows = con.sql(f"""
             SELECT p.ix AS pre_ix, q.ix AS post_ix, e.{weight}::INT AS w
             FROM edges e JOIN ids p ON p.id = e.{pre}
                          JOIN ids q ON q.id = e.{post}
        """).to_arrow_table()
    counters["rows_matched"] = len(rows)
    matrix = build_csr(
        rows["post_ix"].to_numpy(), rows["pre_ix"].to_numpy(), rows["w"].to_numpy(), len(ids)
    )
    return matrix, counters


def graph_stats(matrix):
    incoming = np.diff(matrix.indptr)
    outgoing = np.bincount(matrix.indices, minlength=matrix.shape[0])
    loops = matrix.diagonal()
    return {
        "neuron_slots": matrix.shape[0],
        "connected": int(np.count_nonzero(incoming + outgoing)),
        "no_inputs": int((incoming == 0).sum()),
        "no_outputs": int((outgoing == 0).sum()),
        "pairs": matrix.nnz,
        "synapses": int(matrix.data.sum(dtype=np.int64)),
        "self_pairs": int(np.count_nonzero(loops)),
        "self_synapses": int(loops.sum(dtype=np.int64)),
        "csr_bytes_32bit": matrix.indptr.nbytes + matrix.indices.nbytes + matrix.data.nbytes,
        "max_synapses_per_pair": int(matrix.data.max()),
        "input_degree_p50_p95_p99_max": np.percentile(incoming, [50, 95, 99, 100]).tolist(),
    }


def filter_pairs(matrix, threshold=1):
    if threshold <= 1:
        return matrix
    m = matrix.copy()
    m.data[m.data < threshold] = 0
    m.eliminate_zeros()
    return m


def audit(dataset: str):
    files = {key: value.path() for key, value in SOURCES[dataset].items()}
    table, audit_info = (labels_male if dataset == "male" else labels_fafb)(files)
    ids = table["id"].to_numpy()
    if not np.all(np.diff(ids) > 0) or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Identifiers must be distinct, exact, sorted integers")
    matrix, join_stats = read_edges(dataset, files["edges"], ids)
    arrays = {
        key: np.array([s or "" for s in table[key].to_pylist()], dtype=str)
        for key in ("cell", "sc", "category", "hemi", "nt", "label")
    }
    # Measure count coverage without claiming that the transmitter fixes receptor effects.
    nt_counts = Counter(arrays["nt"].tolist())
    out_sum = np.asarray(matrix.sum(axis=0, dtype=np.int64)).ravel()
    lookup = [
        "ORN_DM1",
        "DM1_lPN",
        "EPG",
        "PFL2",
        "PFL3",
        "DNa01",
        "DNa02",
        "DNg13",
        "MDN",
        "DNp09",
    ]
    summary = {
        "dataset": dataset,
        "inputs": {k: v.sha256 for k, v in SOURCES[dataset].items()},
        **audit_info,
        **join_stats,
        "all": graph_stats(matrix),
        "ge5": graph_stats(filter_pairs(matrix, 5)),
        "nt_cells": nt_counts,
        "nt_synapses": {key: int(out_sum[arrays["nt"] == key].sum()) for key in nt_counts},
        "examples": {
            key: dict(Counter(arrays["hemi"][arrays["cell"] == key].tolist())) for key in lookup
        },
    }
    assert sum(summary["nt_synapses"].values()) == summary["all"]["synapses"]
    if dataset == "fafb":
        assert join_stats["rows_matched"] == join_stats["rows_before_join"]
    COMPILED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    sp.save_npz(COMPILED / f"{dataset}.npz", matrix, compressed=False)
    np.savez_compressed(COMPILED / f"{dataset}-labels.npz", ids=ids, **arrays)
    target = RESULTS / f"{dataset}-audit.json"
    target.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(dataset, summary["all"], flush=True)


def load(dataset, threshold=1):
    matrix = sp.load_npz(COMPILED / f"{dataset}.npz")
    with np.load(COMPILED / f"{dataset}-labels.npz", allow_pickle=False) as data:
        info = {key: data[key] for key in data.files}
    return filter_pairs(matrix, threshold), info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=["male", "fafb"], nargs="+")
    for choice in cli.parse_args().dataset:
        audit(choice)
