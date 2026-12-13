"""Small closed-loop feasibility test. Read trail-design.md for its limits."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
from connectome import load
from inputs import RESULTS
from rates import fused_step, weights

SENSORS = "ORN_DM1"
READOUT = ("DNa01", "DNa02", "DNg13", "DNa03")
BATCH = 32
SPEED, DT, STEPS = 17.7, 0.01, 600
TRIAL_SEED, CALIBRATION_SEED, NULL_SEED = 71403, 1401, 62077


def scramble(counts, nt, seed):
    """Shuffle presynaptic endpoints within equal-count, equal-sign strata."""
    out = counts.copy()
    inhibitory = np.isin(nt, ["gaba", "histamine", "glutamate"])
    key = 2 * out.data + inhibitory[out.indices]
    index = np.argsort(key, kind="stable")
    sizes = np.bincount(key)
    rng = np.random.default_rng(seed)
    old = counts.indices
    offset = 0
    for length in sizes:
        if length > 1:
            ix = index[offset : offset + length]
            out.indices[ix] = rng.permutation(old[ix])
        offset += length
    assert np.array_equal(inhibitory[old], inhibitory[out.indices])
    for values in (None, counts.data):
        expected = np.bincount(old, weights=values, minlength=len(nt))
        after = np.bincount(out.indices, weights=values, minlength=len(nt))
        np.testing.assert_array_equal(expected, after)
    stats = {"unchanged_fraction_before_merge": float(np.mean(old == out.indices))}
    del key, index, sizes
    out.has_sorted_indices = False
    out.has_canonical_format = False
    out.sum_duplicates()
    out.sort_indices()
    np.testing.assert_array_equal(out.sum(axis=1), counts.sum(axis=1))
    stats.update(
        merged_parallel_pairs=counts.nnz - out.nnz,
        diagonal_pairs=int(np.count_nonzero(out.diagonal())),
    )
    return out, stats


class Brain:
    def __init__(self, mat, info):
        import cupy as cp
        from cupyx.scipy.sparse import csr_matrix

        self.w = csr_matrix(weights(mat, info["nt"]))

        def ix(name, side):
            return np.flatnonzero((info["cell"] == name) & (info["hemi"] == side))

        self.olfactory = [cp.array(ix(SENSORS, side)) for side in "LR"]
        outputs = [ix(name, side) for name in READOUT for side in "LR"]
        assert all(len(group) == 1 for group in outputs)
        assert all(len(group) > 0 for group in self.olfactory)
        self.outputs = cp.array(np.concatenate(outputs))
        self.begin()

    def begin(self):
        import cupy as cp

        shape = (self.w.shape[0], BATCH)
        self.x, self.tmp, self.drive = (
            cp.zeros(shape, cp.float32),
            cp.empty(shape, cp.float32),
            cp.zeros(shape, cp.float32),
        )
        self.step = fused_step(self.w, BATCH)

    def advance(self, uv, steps=1):
        import cupy as cp

        assert uv.shape == (BATCH, 2)
        samples = cp.asarray(uv, dtype=cp.float32)
        for side, channels in enumerate(self.olfactory):
            self.drive[channels, :] = samples[:, side]
        for _ in range(steps):
            self.step(self.x, self.drive, self.tmp)
            self.x, self.tmp = self.tmp, self.x
        return cp.asnumpy(self.x[self.outputs, :]).T.astype(float)

    def stationary(self, uv):
        pieces = []
        for batch in np.split(uv, len(uv) // BATCH):
            self.begin()
            pieces.append(self.advance(batch, 32))
        return np.vstack(pieces)


def contrast(uv):
    left, right = uv.T
    return (left - right) / (0.1 + left + right)


def fit(features, target):
    scale = np.maximum(1e-12, np.sqrt(np.mean(features**2, axis=0)))
    z = features / scale
    coeff = np.linalg.solve(z.T @ z + (1e-3 * len(z)) * np.eye(z.shape[1]), z.T @ target)
    return coeff / scale


def fit_naive(features, target):
    raw = features[:, 2] - features[:, 3]
    gain = max(0.0, float(raw @ target) / max(1e-24, float(raw @ raw)))
    return np.array([0, 0, gain, -gain, 0, 0, 0, 0])


def assess(features, weights_, target):
    pred = features @ weights_
    select = np.abs(target) >= 0.1
    return {
        "rmse": float(np.sqrt(np.mean((pred - target) ** 2))),
        "sign_agreement": float((pred[select] * target[select] > 0).mean()),
        "n_nontrivial": int(select.sum()),
    }


def ridge(x):
    return 6 * np.sin(x * 2 * np.pi / 100)


def run(
    brain,
    method,
    coeff=None,
    speed=SPEED,
    course=ridge,
    readout_sigma=None,
    seed=TRIAL_SEED,
    width=BATCH,
    latency=None,
    trace=None,
):
    # The simulation engine alone knows x and y. Neural decoding sees activities.
    rng = np.random.default_rng(seed)
    noise_rng = np.random.default_rng(seed + 500)
    x = x0 = rng.uniform(0, 100, width)
    y = course(x) + rng.uniform(-3, 3, width)
    theta = rng.uniform(-0.2, 0.2, width)
    turn_noise = rng.normal(0, 0.06 * np.sqrt(DT), size=(STEPS, width))
    offsets = np.array([1.3, -1.3])
    paths = np.zeros((STEPS + 1, width, 2))
    paths[0] = np.stack((x, y), axis=1)
    if brain is not None:
        brain.begin()
    t0 = time.perf_counter()
    for t in range(STEPS):
        if latency is not None:
            before = time.perf_counter_ns()
        c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
        sx = x[:, None] + 4.5 * c - offsets * s
        sy = y[:, None] + 4.5 * s + offsets * c
        uv = np.exp(-0.5 * ((sy - course(sx)) / 4) ** 2)
        if brain is None:
            if method != "direct":
                raise ValueError(method)
            z = contrast(uv)
        else:
            if method == "disconnected":
                uv.fill(0)
            readout = brain.advance(uv)
            if readout_sigma is not None:
                readout += readout_sigma * noise_rng.standard_normal(readout.shape)
            z = readout @ coeff
        theta = theta + DT * np.clip(14 * z, -4, 4) + turn_noise[t]
        x = x + speed * DT * np.cos(theta)
        y = y + speed * DT * np.sin(theta)
        paths[t + 1, :, :] = np.stack((x, y), axis=1)
        if latency is not None:
            latency.append((time.perf_counter_ns() - before) / 1e6)
    elapsed = time.perf_counter() - t0
    if trace is not None:
        trace.append(paths)
    err = np.abs(paths[1:, :, 1] - course(paths[1:, :, 0]))
    advance = (x - x0) / (speed * DT * STEPS)
    inside = (err <= 4).mean(axis=0)
    ok = (inside >= 0.8) & (advance >= 0.8)
    return {
        "successes": int(ok.sum()),
        "n": width,
        "median_inside": float(np.median(inside)),
        "median_advance": float(np.median(advance)),
        "median_of_mean_abs_error_mm": float(np.median(err.mean(axis=0))),
        "elapsed_s": round(elapsed, 4),
        "inside": inside.round(5).tolist(),
        "advance": advance.round(5).tolist(),
        "worker_0_xy_every_0.1s": paths[::10, 0, :].round(5).tolist(),
    }


def evaluate(dataset, args):
    import cupy as cp

    rng = np.random.default_rng(CALIBRATION_SEED)
    train = rng.uniform(0, 1, (64, 2))
    train[:4] = [[0, 0], [1, 1], [1, 0], [0, 1]]
    test = rng.uniform(0, 1, (64, 2))
    result = {
        "dataset": dataset,
        "settings": {
            "workers": BATCH,
            "dt_s": DT,
            "speed_mm_s": args.speed,
            "steps": STEPS,
            "trial_seed": TRIAL_SEED,
            "calibration_seed": CALIBRATION_SEED,
            "null_seed": args.null_seed,
            "readout_each_LR": list(READOUT),
        },
        "static": {},
        "trail": {},
    }
    counts, info = load(dataset)

    def score(key, brain, coeff=None):
        data = run(brain, key, coeff, args.speed)
        result["trail"][key] = data
        print(dataset, key, data["successes"], data["median_inside"], data["elapsed_s"], flush=True)

    score("direct", None)
    for intact in [True, False]:
        if intact:
            brain = Brain(counts, info)
        else:
            null, result["scramble"] = scramble(counts, info["nt"], args.null_seed)
            brain = Brain(null, info)
            del null
        training = brain.stationary(train)
        held_out = brain.stationary(test)
        y, expected = contrast(train), contrast(test)
        fitted = fit(training, y)
        if intact:
            original = fitted.copy()
            coef = {"naive": fit_naive(training, y), "calibrated": fitted}
            score("disconnected", brain, fitted)
        else:
            coef = {"null_frozen": original, "null_refit": fitted}
        for key, c in coef.items():
            report = assess(held_out, c, expected)
            report["coefs"] = c.tolist()
            noise_rng = np.random.default_rng(550)
            # Stress test in arbitrary normalized activity units, not physiology.
            noise = noise_rng.normal(size=(100, *held_out.shape))
            report["mean_rmse_noise"] = {
                str(sigma): float(
                    np.mean([assess(held_out + sigma * n, c, expected)["rmse"] for n in noise])
                )
                for sigma in [1e-6, 1e-5]
            }
            result["static"][key] = report
            score(key, brain, c)
        del brain
        cp.get_default_memory_pool().free_all_blocks()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"{dataset}-trail.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--datasets", nargs="+", choices=["male", "fafb"], default=["male", "fafb"])
    cli.add_argument("--speed", type=float, default=SPEED)
    cli.add_argument("--null-seed", type=int, default=NULL_SEED)
    cli.add_argument("--output", type=type(RESULTS), default=RESULTS)
    args = cli.parse_args()
    for dataset in args.datasets:
        evaluate(dataset, args)
