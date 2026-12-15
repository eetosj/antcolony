"""Export sampled observations to a portable, offline viewer.

The Parquet bundle remains authoritative. Fixed-width columns are flattened
in (tick, worker, feature) order. Cell IDs remain strings throughout.
"""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .archive import inspect, matrix
from .model import ACT, FRAME

HERE = Path(__file__).resolve().parent
LIMIT = 240 * 1024**2
FLUX = ("drink", "transfer", "store", "consume", "refill", "replace", "discard", "supply")
ATTRIBUTION = {
    "male": """<p class="small">Cell IDs and wiring from
<a href="https://male-cns.janelia.org/download/" target="_blank" rel="noreferrer">MaleCNS v1.0</a>,
FlyEM at HHMI Janelia Research Campus and collaborators,
<a href="https://doi.org/10.1016/j.cell.2026.08.015" target="_blank" rel="noreferrer">Berg et al.</a>
under <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">CC BY 4.0</a>.
We converted contact counts to signed normalized weights and simulated activity.</p>""",
    "fafb": """<p class="small">Cell IDs and wiring from the
<a href="https://zenodo.org/records/10676866" target="_blank" rel="noreferrer">FlyWire Consortium, FAFB v783</a>,
<a href="https://doi.org/10.1038/s41586-024-07558-y" target="_blank" rel="noreferrer">Dorkenwald et al.</a>
and <a href="https://github.com/flyconnectome/flywire_annotations/releases/tag/v3.2.0" target="_blank" rel="noreferrer">v3.2.0 annotations</a>.
We converted contact counts to signed normalized weights and simulated activity.
See the <a href="https://flywire.ai/guidelines" target="_blank" rel="noreferrer">data guidelines</a>.</p>""",
}


def pack(array):
    data = gzip.compress(
        memoryview(np.ascontiguousarray(array)).cast("B"), compresslevel=5, mtime=0
    )
    return base64.b64encode(data).decode("ascii")


def checked_size(count):
    if count > LIMIT:
        raise ValueError(
            "This capture is too large for portable playback. Export a shorter window using --from-tick and --to-tick."
        )


def metadata(m, spec, hi):
    """Keep live snapshots and portable replay in the same column order."""
    engine = m["engine"]
    cols = FRAME[2:]
    ports = engine.get("ports")
    stride = len(cols)
    if ports:
        stride += len(ports["channels"]) + len(ports["probes"]) + len(ACT)
    return dict(
        title=spec["title"],
        description=spec["description"],
        run=m["run"],
        dt=m["dt"],
        start=m["start"],
        stop=m["stop"],
        world=spec["world"],
        controller=spec["controller"],
        backend=engine["backend"],
        release=engine["graph"]["release"] if ports else None,
        graph=engine["graph"]["graph"] if ports else None,
        ports=ports,
        coefficients=engine["calibration"]["coefficients"] if ports else None,
        interventions=[e for e in spec["interventions"] if e["tick"] < hi],
        ticks=[],
        shape=m["field_shape"],
        columns=cols,
        stride=stride,
        kinds=FLUX,
        initial=m["initial_ledger"],
        actions=ACT,
        delay=engine.get("delay"),
        columnsTiming=m["sampling"],
    )


def encode(folder, first=None, last=None):
    path = Path(folder)
    m, spec = inspect(path)
    start, stop = m["start"], m["stop"]
    lo = start if first is None else first
    hi = stop if last is None else last
    if not start <= lo <= hi <= stop:
        raise ValueError(f"Choose a replay window inside ticks {start} through {stop}")
    where = [("tick", ">=", lo), ("tick", "<=", hi)]
    n = len(m["initial"])
    cols = FRAME[2:]
    meta = metadata(m, spec, hi)
    ports, stride = meta["ports"], meta["stride"]
    fpath = path / "frames.parquet"
    estimated = (1 + (hi - lo) // spec["stride"] + 1) * n * stride * 4
    checked_size(estimated)
    table = pq.read_table(fpath, filters=where)
    if not table.num_rows or table.num_rows % n:
        raise ValueError(
            "No complete frames in this interval. Select a range containing a sampled tick."
        )
    ticks = table["tick"].to_numpy().reshape(-1, n)
    ids = np.array([q["id"] for q in spec["world"]["workers"]])
    if (
        np.any(ticks != ticks[:, 0, None])
        or np.any(np.diff(ticks[:, 0]) <= 0)
        or np.any(table["worker"].to_numpy().reshape(-1, n) != ids)
    ):
        raise ValueError("Invalid frame ordering")
    ticks = ticks[:, 0]
    meta["ticks"] = ticks.tolist()
    data = np.empty((len(table), stride), dtype="<f4")
    for j, key in enumerate(cols):
        data[:, j] = table[key].to_numpy()
    del table
    if ports:
        p = pq.read_table(path / "probes.parquet", filters=where)
        if (
            len(p) != len(data)
            or np.any(p["worker"].to_numpy().reshape(-1, n) != ids)
            or np.any(p["tick"].to_numpy().reshape(-1, n) != ticks[:, None])
        ):
            raise ValueError("Probe rows must match frames")
        offset = len(cols)
        for key in ("input", "activity", "preclamp"):
            a = matrix(p[key])
            data[:, offset : offset + a.shape[1]] = a
            offset += a.shape[1]
        del p
    blobs = {"frames": pack(data)}
    del data

    # Include earlier transactions so a cropped export shows the correct inventories.
    p = path / "events.parquet"
    transfers = pq.read_table(
        p,
        columns=["tick", "type", "worker", "other", "volume", "sugar"],
        filters=[("type", "in", list(FLUX)), ("tick", "<=", hi)],
    )
    total = estimated + len(transfers) * 48
    checked_size(total)
    flux = np.empty((len(transfers), 6), dtype="<f8")
    for j, key in enumerate(transfers.column_names):
        if key == "type":
            flux[:, j] = np.array([FLUX.index(v) for v in transfers[key].to_pylist()])
        else:
            flux[:, j] = transfers[key].to_numpy()
    blobs["flux"] = pack(flux.reshape(-1))

    meta["fieldTicks"] = []
    if "fields.parquet" in m["sha256"]:
        p = path / "fields.parquet"
        ft = pq.read_table(p, columns=["tick"])["tick"].to_numpy()
        left = max(0, np.searchsorted(ft, ticks[0], side="right") - 1)
        included = ft[left : np.searchsorted(ft, ticks[-1], side="right")]
        if len(included):
            size = int(np.prod(m["field_shape"]))
            checked_size(total + len(included) * size)
            # Map concentration to 8-bit display intensity. Never feed this back into sensing.
            intensities = np.empty((len(included), size), dtype=np.uint8)
            meta["fieldTicks"] = included.tolist()
            table = pq.ParquetFile(p)
            i = 0
            for batch in table.iter_batches(64, columns=["tick", "concentration"]):
                for t, value in zip(batch.column(0), batch.column(1), strict=True):
                    if i == len(included):
                        break
                    if t.as_py() != included[i]:
                        continue
                    concentration = np.frombuffer(value.as_buffer(), dtype="<f4")
                    intensities[i] = np.rint(-255 * np.expm1(-2.2 * concentration))
                    i += 1
                if i == len(included):
                    break
            if i != len(included):
                raise ValueError("Incomplete field grid")
            blobs["field"] = pack(intensities)
    return meta, blobs


def export_html(folder, output, *, first=None, last=None):
    path = Path(output)
    if path.suffix.lower() not in (".htm", ".html"):
        raise ValueError("Use an .html filename")
    if path.resolve().is_relative_to(Path(folder).resolve()):
        raise ValueError("Save the replay outside the recorded run directory")
    meta, blobs = encode(folder, first, last)
    html = render_html(meta, blobs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def render_html(meta, blobs, *, websocket=None):
    parts = [
        f'<script type="application/octet-stream" id="data-{k}">{v}</script>'
        for k, v in blobs.items()
    ]
    header = json.dumps(meta, separators=(",", ":"), ensure_ascii=True, allow_nan=False).replace(
        "<", "\\u003c"
    )
    script = (HERE / "viewer.js").read_text()
    if "</script" in script.lower():
        raise ValueError("Unexpected closing tag in viewer")
    html = (HERE / "viewer.html").read_text().replace("/*SCRIPT*/", script)
    if websocket:
        html = html.replace("<body>", '<body data-live="true">').replace(
            "img-src data: blob:", f"img-src data: blob:; connect-src {websocket}"
        )
    html = html.replace("<!--CREDIT-->", ATTRIBUTION.get(meta["controller"].get("graph"), ""))
    html = html.replace(
        "<!--DATA-->",
        f'<script type="application/json" id="record">{header}</script>' + "".join(parts),
    )
    return html
