"""Audit the portable recording, independent of GPU or cached data availability."""

from __future__ import annotations

import base64
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from colony.world.archive import inspect
from colony.world.model import file_hash, fingerprint
from colony.world.observers import summarize
from colony.world.trace import trace
from colony.world.viewer import encode, export_html

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "world-results"


@pytest.mark.parametrize("name", ["arena", "corridor"])
def test_portable_data_match_recording(tmp_path, name):
    folder = RESULTS / "replays" / name
    m, spec = inspect(folder)
    assert summarize(folder, m, spec) == json.loads((folder / "summary.json").read_text())
    meta, parts = encode(folder)
    published = ROOT / (
        "Colony-world-replay.html" if name == "arena" else "Colony-corridor-replay.html"
    )
    html = published.read_text()
    assert json.loads(re.search(r'id="record">(.*?)</script>', html)[1]) == json.loads(
        json.dumps(meta)
    )
    for k, data in parts.items():
        stored = re.search('id="data-' + k + '">(.*?)</script>', html)[1]
        assert gzip.decompress(base64.b64decode(stored)) == gzip.decompress(base64.b64decode(data))
    # Gzip streams can differ across zlib versions even for identical arrays.
    fresh = export_html(folder, tmp_path / "replay.html").read_text()

    def layout(s):
        return re.sub(r'(id="data-[a-z]+">)[^<]+', r"\1", s)

    assert layout(html) == layout(fresh)
    assert m["engine"]["graph"]["graph"]["neuron_slots"] == 166700
    assert (
        len(meta["ticks"]) * len(m["initial"])
        == pq.ParquetFile(folder / "frames.parquet").metadata.num_rows
    )


def test_documented_example_and_receptor_loss():
    d = trace(RESULTS / "replays" / "arena", 275, 3, "drink")
    assert d["command"] == 1 and d["drive_from_boundary"] == 273
    assert d["state_after_step"]["intake"] == pytest.approx(0.000042798, rel=1e-4)
    assert d["preclamp"] == pytest.approx(1.2821973, abs=1e-6)
    assert d["inputs"][4]["drive"] == pytest.approx(0.895)
    assert len(d["contributions"]) == 32 and abs(d["reconstruction_error"]) < 1e-10
    path = RESULTS / "replays" / "corridor"
    zero = trace(path, 925, 0, "drink")
    assert all(c["drive"] == 0 for c in zero["inputs"])
    assert np.max(list(zero["actuators"].values())) < 1e-5
    assert trace(path, 1100, 0, "drink")["command"] == 1


@pytest.mark.parametrize("index", [0, 1, 2])
def test_protocol_history_and_counts(index):
    folder = RESULTS / f"screen-{index}"
    report = json.loads((folder / "report.json").read_text())
    frozen = json.loads((folder / "frozen.json").read_text())
    assert frozen == json.loads((RESULTS / f"lock-{index}.json").read_text())
    assert frozen.pop("id") == report["id"] == fingerprint(frozen)
    assert frozen["protocol"] == file_hash(ROOT / "docs/phase2-protocol.md")
    assert frozen["calibration_sha256"] == file_hash(RESULTS / "calibration.json")
    for filename, digest in report["output_sha256"].items():
        assert file_hash(folder / filename) == digest
    assert pq.ParquetFile(folder / "choices.parquet").metadata.num_rows == 6000
    assert pq.ParquetFile(folder / "corridor.parquet").metadata.num_rows == 1000
    assert report["passed"] == (index > 0)
    if index == 2:
        for path, digest in frozen["hashes"].items():
            assert file_hash(ROOT / path) == digest
