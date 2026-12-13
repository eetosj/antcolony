"""Cross-check saved measurements without requiring data downloads or a GPU."""

import json

import pytest
from inputs import RESULTS


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text())


@pytest.mark.parametrize(
    "ds,n,pairs,contacts",
    [("male", 166700, 25582938, 124177617), ("fafb", 139255, 15091983, 54492922)],
)
def test_reports(ds, n, pairs, contacts):
    graph = read(ds + "-audit")["all"]
    assert graph["neuron_slots"] == n and graph["pairs"] == pairs and graph["synapses"] == contacts
    assert graph["csr_bytes_32bit"] == 8 * pairs + 4 * (n + 1)
    assert read(ds + "-probe")["eight_step_max_abs_cpu_gpu_error"] < 2e-5
    for study in ("bench-1", "bench-5", "layout"):
        for r in read(ds + "-" + study)["measurements"]:
            assert r["max_error_vs_reference"] <= 2e-5
            assert 0 < r["p10_ms"] <= r["median_ms"] <= r["p90_ms"]
    for r in read(ds + "-closed-gpu"):
        assert r["sampled_max_error"] < 2e-5
        if "successes" in r:
            assert r["max_recorded_delta_vs_cpu_mm"] < 0.001
            assert r["successes"] == r["workers"]
    rows = read(ds + "-robustness")
    assert len(rows) == 11
    for r in rows:
        assert r["nominal"]["successes"] == 32 and r["challenge"]["successes"] == 32
    assert read(ds + "-trail")["trail"]["disconnected"]["successes"] == 0


def test_conditional_replay():
    trials = [r for group in read("spike-replay")["trials"] for r in group["trials"]]
    assert len(trials) == 60 and sum(r["exact"] for r in trials) == 614325
    assert all(r["reference"] == r["replay"] == r["exact"] for r in trials)


def test_ant_donors():
    obs = read("ants")
    assert obs["travel"]["ants"] == 46 and obs["travel"]["donor_ids"] == 4
    assert len(obs["counts"]["control_fragments"]) == 9


@pytest.mark.parametrize("dataset", ["male", "fafb"])
def test_precision_and_microbatch_reports(dataset):
    standard, cached, feedback = read(dataset + "-mirror")
    assert all(len(tr["trials"]) == 6 for tr in (standard, cached, feedback))
    for variant in (cached, feedback):
        assert all(t["short_equivalence"] for t in variant["trials"])
    row, tiled = read(dataset + "-population")
    for run in (row, tiled):
        assert run["workers"] == 1000 and run["columns"] == 1024
        assert run["steps"] == len(run["latency_ms"]) == 120
        assert run["max_delta_mm"] < 0.001
        assert abs(sum(run["latency_ms"]) / 1000 - run["elapsed_s"]) < 0.1
