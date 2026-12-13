"""Validate and recompute recorded neural signals, optionally exporting an offline view."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from .brain import Brain
from .graphs import Graph, digest
from .protocols import Ports
from .validation import compare


def replay(folder, backend="auto", threads=0, exact=False, html=None):
    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_text())
    graph = Graph(meta["graph"]["dataset"])
    ports = Ports(graph)
    if graph.manifest != meta["graph"] or ports.metadata() != meta["ports"]:
        raise ValueError("Graph version or neural channels changed")
    t, b = meta["steps"], meta["workers"]
    if t < 1 or b < 1:
        raise ValueError("Empty trace")
    arrays = {}
    with np.load(folder / "trace.npz", allow_pickle=False) as f:
        for name, shape, dtype in [
            ("stimulus", (t, 2, b), np.float32),
            ("activity", (t, 4, b), np.float32),
            ("elapsed_ns", (t,), np.int64),
        ]:
            data = f[name]
            if data.shape != shape or data.dtype != dtype or digest(data) != meta["hashes"][name]:
                raise ValueError(f"Trace mismatch for {name}")
            arrays[name] = data
    brain = Brain(graph, b, ports.inputs, ports.probes, backend=backend, threads=threads)
    max_error = 0.0
    for i, signal in enumerate(arrays["stimulus"]):
        observed = brain.step(ports.expand(signal))
        max_error = max(max_error, compare(observed, arrays["activity"][i], f"tick {i + 1}", exact))
    print(
        f"Replayed {t} ticks for {b} workers on {brain.info['backend']} | maximum error {max_error:.4g}"
    )
    if html:
        data = np.concatenate((arrays["stimulus"], arrays["activity"]), axis=1)
        payload = dict(
            workers=b,
            steps=t,
            release=graph.manifest["release"],
            n=graph.n,
            pairs=graph.pairs,
            graph=graph.id,
            inputs=[len(ports.left), len(ports.right)],
            probes=ports.metadata()["probes"],
            runtime=meta["runtime"]["backend"],
            seed=meta["seed"],
            device=meta["runtime"]["device"],
            error=max_error,
            replay=brain.info["backend"],
            samples=base64.b64encode(data.astype("<f4", copy=False).tobytes()).decode(),
        )
        template = Path(__file__).with_name("trace.html").read_text()
        payload_json = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
        path = Path(html)
        if path.suffix.lower() != ".html":
            raise ValueError("Use an .html filename")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(template.replace("__TRACE_DATA__", payload_json))
        print(f"Saved viewer to {path}")
    return max_error
