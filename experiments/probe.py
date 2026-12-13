"""Probe sided input, propagation, isolation and saturation in the real graphs.

This is an engineering check for a proposed rate model. A unit pulse is
arbitrary and does not model natural stimulation or establish a behavior.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from connectome import filter_pairs, load
from inputs import RESULTS
from rates import fused_step, reference, weights

CELLS = ("ORN_DM1", "DM1_lPN", "PFL3", "DNa02", "DNg13", "LAL010", "DNp09", "MDN", "EPG")
PAIRS = (
    ("ORN_DM1", "DM1_lPN"),
    ("PFL3", "DNa02"),
    ("PFL3", "DNg13"),
    ("PFL3", "LAL010"),
    ("LAL010", "DNa02"),
)
CONDITIONS = ["none", "odor_L", "odor_R", "odor_both", "pfl_L", "pfl_R", "odor_L_copy", "none_copy"]
# A different assignment of stimuli to workers must only permute the results.
PERMUTE = [5, 6, 3, 0, 7, 4, 1, 2]


def indices(info):
    return {
        f"{key}_{s}": np.flatnonzero((info["cell"] == key) & (info["hemi"] == s))
        for key in CELLS
        for s in ("L", "R")
    }


def connections(matrix, groups):
    return {
        f"{pre}_to_{post}": [
            [int(matrix[groups[f"{post}_{a}"], :][:, groups[f"{pre}_{b}"]].sum()) for b in "LR"]
            for a in "LR"
        ]
        for pre, post in PAIRS
    }


def drive(n, groups):
    u = np.zeros((n, len(CONDITIONS)), np.float32)
    for side, column, other in (("L", 1, 4), ("R", 2, 5)):
        u[groups["ORN_DM1_" + side], column] = 1
        u[groups["ORN_DM1_" + side], 3] = 1
        u[groups["PFL3_" + side], other] = 1
    u[:, 6] = u[:, 1]
    return u


def response(w, u, groups, gpu=True, steps=48, pulse_steps=16):
    x = np.zeros_like(u, order="C")
    snapshots = []
    access = np.concatenate(list(groups.values()))
    cuts = np.cumsum([len(rows) for rows in groups.values()])[:-1]
    if gpu:
        import cupy as cp
        from cupyx.scipy.sparse import csr_matrix

        step = fused_step(csr_matrix(w), u.shape[1])
        x, y = cp.zeros(x.shape, dtype=cp.float32), cp.empty(x.shape, dtype=cp.float32)
        stimulus = cp.array(u, order="C")
        batch_ids = cp.array(access)
    else:
        stimulus = u.copy(order="C")
    for t in range(steps):
        if t == pulse_steps:
            stimulus.fill(0)
        if gpu:
            step(x, stimulus, y)
            x, y = y, x
            snapshots.append(x[batch_ids])
        else:
            x = reference(w, x, stimulus)
            snapshots.append(x[access])
    if gpu:
        traces = cp.asnumpy(cp.stack(snapshots))
        x = cp.asnumpy(x)
    else:
        traces = np.stack(snapshots)
    assert np.isfinite(traces).all() and np.isfinite(x).all()
    return np.stack([part.mean(axis=1) for part in np.split(traces, cuts, axis=1)], axis=1), x


def summary(traces, groups):
    idx = {key: i for i, key in enumerate(groups)}
    out = {}
    for c in (1, 2, 3, 4, 5):
        focus = {}
        for cell in ("DM1_lPN", "DNa02", "DNg13"):
            lr = traces[:, [idx[cell + "_L"], idx[cell + "_R"]], c]
            diff = lr[:, 0] - lr[:, 1]
            peak = np.argmax(np.abs(diff))
            focus[cell] = {
                "end_of_pulse_LR": [float(x) for x in lr[15]],
                "peak_signed_L_minus_R": float(diff[peak]),
                "peak_step": int(peak + 1),
            }
        out[CONDITIONS[c]] = focus
    return out


def evaluate(dataset, gpu):
    counts, info = load(dataset)
    groups = indices(info)
    assert all(len(group) for group in groups.values())
    u = drive(counts.shape[0], groups)
    result = {
        "dataset": dataset,
        "backend": "fused" if gpu else "scipy",
        "pulse_steps": 16,
        "total_steps": 48,
        "direct_synapses_post_rows_pre_columns_LR": {},
        "group_sizes": {k: len(v) for k, v in groups.items()},
        "variants": {},
    }
    for cutoff, glu, residual, label in [
        (1, -1, 1, "full"),
        (5, -1, 1, "ge5"),
        (1, 1, 1, "glutamate_positive"),
        (1, -1, 0, "residual_silent"),
    ]:
        mat = filter_pairs(counts, cutoff)
        result["direct_synapses_post_rows_pre_columns_LR"][str(cutoff)] = connections(mat, groups)
        w = weights(mat, info["nt"], glu, residual)
        traces, final = response(w, u, groups, gpu)
        # Silence, exact copies, column permutation, then a targeted disconnection.
        assert not np.count_nonzero(traces[:, :, [0, 7]]) and not np.count_nonzero(final[:, [0, 7]])
        np.testing.assert_array_equal(final[:, 1], final[:, 6])
        np.testing.assert_array_equal(traces[:, :, 1], traces[:, :, 6])
        result["variants"][label] = summary(traces, groups)
        if label == "full":
            alt, final_alt = response(w, u[:, PERMUTE], groups, gpu)
            np.testing.assert_array_equal(alt, traces[:, :, PERMUTE])
            np.testing.assert_array_equal(final_alt, final[:, PERMUTE])
            if gpu:
                ref, fx = response(w, u, groups, False, steps=8)
                check, fy = response(w, u, groups, True, steps=8)
                discrepancy = float(max(np.max(np.abs(fx - fy)), np.max(np.abs(ref - check))))
                assert discrepancy < 2e-5
                result["eight_step_max_abs_cpu_gpu_error"] = discrepancy
            w.data[np.isin(w.indices, groups["ORN_DM1_L"])] = 0
            silenced, _ = response(w, u, groups, gpu)
            output = list(groups).index("DM1_lPN_L")
            assert np.max(np.abs(traces[:, output, 1])) > 0
            assert np.max(np.abs(silenced[:, output, 1])) == 0
            # Compare two columns of the *same* lesioned graph. Left ORNs can
            # receive recurrent input, so an intact right-only run is not a control.
            other = [i for i, k in enumerate(groups) if k != "ORN_DM1_L"]
            np.testing.assert_array_equal(silenced[:, other, 3], silenced[:, other, 2])
            result["max_feedback_effect_on_right_only_lPN_L"] = float(
                np.max(np.abs(silenced[:, output, 2] - traces[:, output, 2]))
            )
            result["checks_passed"] = [
                "zero controls",
                "duplicate inputs",
                "worker permutation",
                "disconnect left receptor outputs",
            ]
    (RESULTS / f"{dataset}-probe.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for k, v in result["variants"].items():
        print(dataset, k, [f"{c}: {d['DNa02']['peak_signed_L_minus_R']:.5g}" for c, d in v.items()])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cpu", action="store_true")
    args = cli.parse_args()
    for dataset in ["male", "fafb"]:
        evaluate(dataset, not args.cpu)
