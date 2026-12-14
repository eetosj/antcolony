"""Calibrate engineering motor proxies on independent synthetic sensor combinations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from colony import Brain, Graph
from colony.graphs import MODEL
from colony.protocols import write_json
from colony.world.model import ACT, fingerprint
from colony.world.neural import ADAPTER, CHANNELS, Ports, calibration_path

WIDTH = 64
SETTLE = 32


def inputs(count, rng):
    # Include absence, single-channel pulses and combined stimulation. No arena
    # position, fork label or navigation endpoint participates in calibration.
    x = rng.uniform(0, 1, (count, len(CHANNELS)))
    x[:, :7] *= rng.uniform(0, 1, (count, 7)) < np.array([0.56, 0.56, 0.52, 0.52, 0.4, 0.6, 0.35])
    x[:, 6] = x[:, 6] > 0
    x[:, 7:] = rng.uniform(0.32, 0.68, (count, 2))
    x[: len(CHANNELS)] = np.eye(len(CHANNELS))
    x[len(CHANNELS)] = 0
    return np.asarray(x, np.float32)


def targets(x):
    left, right, wl, wr, taste, stretch, nest, a, b = np.tanh(x.astype(float)).T
    tone = a + b
    # Continuous pre-clamp proxy commands. No intercept means neural silence
    # forces all actuators off. Each command is decoded from activity alone.
    return np.stack(
        (
            0.48 * tone - 0.92 * taste + 0.12 * stretch - 0.14 * (wl + wr) - 0.08 * nest,
            1.65 * (left - right) + 1.4 * (wr - wl) + 0.6 * (a - b),
            2.1 * taste - 0.18 * tone - 0.26 * stretch,
            1.6 * nest + 0.85 * stretch - 0.69 * tone,
            1.5 * nest - 0.85 * stretch - 0.12 * tone,
            0.97 * stretch - 0.20 * tone,
        ),
        axis=1,
    )


def collect(brain, ports, x):
    outputs = []
    for block in np.split(x, len(x) // WIDTH):
        brain.reset()
        outputs.append(brain.step(ports.expand(block), SETTLE).T)
    return np.vstack(outputs)[:, : ports.nmotor].astype(float)


def fit(features, desired, penalty):
    scale = np.maximum(1e-12, np.sqrt((features**2).mean(axis=0)))
    z = features / scale
    w = np.linalg.solve(z.T @ z + np.eye(len(scale)) * penalty * len(z), z.T @ desired)
    return w / scale[:, None]


def score(x, features, coeff):
    expected = targets(x)
    measured = features @ coeff
    mask = np.abs(expected[:, 1]) > 0.1
    return dict(
        preclamp_rmse=np.sqrt(((expected - measured) ** 2).mean(axis=0)).tolist(),
        sign_accuracy=float(np.mean(expected[mask, 1] * measured[mask, 1] > 0)),
        n_turns=int(mask.sum()),
        max_error=np.max(np.abs(measured - expected), axis=0).tolist(),
    )


def dynamic(brain, ports, rng, steps=400):
    """Unrelated, piecewise-stationary inputs for transient response measurements."""
    brain.reset()
    x = inputs(WIDTH, rng)
    desired = []
    measured = []
    for t in range(steps):
        trial = np.roll(inputs(WIDTH, rng), t, axis=0)
        mask = rng.random(x.shape) < 0.095
        x[mask] = trial[mask]
        desired.append(targets(x))
        measured.append(brain.step(ports.expand(x)).T)
    return np.stack(measured)[:, :, : ports.nmotor].astype(float), np.stack(desired)


def delayed(y, lag):
    weights = np.exp(-0.5 * ((np.arange(24) - lag) / 2.8) ** 2)
    weights /= weights.sum()
    smooth = np.zeros_like(y)
    for i, w in enumerate(weights):
        smooth[i:] += y[: len(y) - i] * w
    return smooth


def calibrate(key, backend, transient=False):
    g = Graph(key)
    ports = Ports(g)
    brain = Brain(g, WIDTH, ports.inputs, ports.probes, backend=backend)
    rng = np.random.default_rng(815014)
    train, test = inputs(1536, rng), inputs(512, rng)
    features = collect(brain, ports, train)
    check = collect(brain, ports, test)
    coeff = fit(features, targets(train), 1e-5)
    details = {}
    if transient:
        # Fix the proxy response shape before measuring closed-loop outcomes.
        measured, desired = dynamic(brain, ports, rng, 600)
        x_test, y_test = dynamic(brain, ports, rng, 240)

        def loss(w, lag):
            return np.sqrt(np.mean((x_test @ w - delayed(y_test, lag)) ** 2, axis=(0, 1))).tolist()

        lag = 8
        details["settled_only_rmse"] = loss(coeff, lag)
        xs = np.vstack([features * 2, measured.reshape(-1, ports.nmotor)])
        ys = np.vstack([targets(train) * 2, delayed(desired, lag).reshape(-1, len(ACT))])
        coeff = fit(xs, ys, 1e-5)
        details.update(sequence_rmse=loss(coeff, lag), lag=lag, train_steps=600, test_steps=240)
    metrics = score(test, check, coeff)
    print(key, "synthetic holdout", metrics, flush=True)
    return dict(
        adapter=ADAPTER,
        graph=g.id,
        model=MODEL,
        seed=815014,
        ports_sha256=fingerprint(ports.manifest()),
        channels=CHANNELS,
        outputs=ACT,
        features=ports.labels[: ports.nmotor],
        coefficients=coeff.tolist(),
        ridge=1e-5,
        settle_ticks=SETTLE,
        batch=WIDTH,
        train=len(train),
        test=len(test),
        metrics=metrics,
        transient=details,
        backend=brain.info["backend"],
        purpose="Synthetic sensor-to-command calibration for a local closed-loop engineering check",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--graphs", nargs="+", default=["male", "fafb"], choices=["male", "fafb"])
    cli.add_argument("--backend", default="auto", choices=["auto", "cpu", "cuda"])
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--transient", action="store_true")
    args = cli.parse_args()
    for graph in args.graphs:
        write_json(
            args.output / calibration_path(graph).name,
            calibrate(graph, args.backend, args.transient),
        )
