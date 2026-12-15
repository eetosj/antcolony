"""Calibrate neural gains using synthetic input combinations, without any world or routes."""

import argparse
from pathlib import Path

import numpy as np

from colony import Brain, Graph
from colony.graphs import MODEL
from colony.protocols import write_json
from colony.world.compass import ADAPTER, CALIBRATION, CompassPorts, basis
from colony.world.model import ACT, fingerprint
from experiments.world_readout import fit, inputs

BATCH = 32


def collect(net, p, sensory, heading, goal):
    result = []
    for ii in np.split(np.arange(len(heading)), len(heading) // BATCH):
        net.reset()
        x = sensory[ii]
        epg, fc = 0.95 * heading[ii] @ p.wedges.T, goal[ii] @ p.columns.T
        prev = np.zeros((BATCH, len(p.probes)))
        for _ in range(32):
            u = np.column_stack((x, epg, fc, p.coincidence(prev)))
            prev = net.step(p.expand(u)).T
        result.append(prev)
    return np.vstack(result).astype(float)


def design(net, p, rng, n):
    x = inputs(n, rng)
    h = rng.uniform(-np.pi, np.pi, n)
    g = rng.uniform(-np.pi, np.pi, n)
    strength = rng.choice([0, 0, 0, 0.6, 1, 1], n)
    y = collect(net, p, x, basis(h), strength[:, None] * basis(g))
    left, right, wl, wr, taste, stretch, nest, a, b = np.tanh(x.astype(float)).T
    tone = a + b
    cue = np.column_stack((left - right, wr - wl, a - b, strength * np.sin(g - h)))
    motor = np.column_stack(
        (
            0.45 * tone - 1.15 * taste - 0.95 * nest - 0.08 * (wl + wr),
            0.88 * cue[:, 0] + 0.78 * cue[:, 1] + 0.38 * cue[:, 2] + 0.84 * cue[:, 3],
            2.8 * taste - 0.32 * tone,
            2.5 * nest - 0.32 * tone,
            0.0 * nest,
            0.0 * nest,
        )
    )
    return y, motor, stretch / np.tanh(1.0), cue


def calibrate(backend):
    g = Graph("male")
    p = CompassPorts(g)
    net = Brain(g, BATCH, p.inputs, p.probes, backend=backend)
    # Learn column tuning from measured travel responses to equally spaced
    # headings. Opponent modulation converts accumulated travel into a goal.
    h = basis(np.arange(64) * (np.pi / 32))
    y = collect(net, p, np.zeros((64, 9)), h, np.zeros_like(h))
    hd = y[:, p.groups["hDeltaB"]]
    travel = fit(hd, -h @ p.columns.T, 0.01)
    print("travel tuning error", np.std(hd @ travel + h @ p.columns.T), flush=True)
    seed = 9077
    rng = np.random.default_rng(seed)
    y, motor, stretch, _ = design(net, p, rng, 1024)
    coeff = fit(y[:, : p.nmotor], motor, 0.0002)
    gut = fit(y[:, p.groups["GNG359"]], stretch[:, None], 0.001).ravel()
    check, reference, distention, _ = design(net, p, rng, 256)
    rmse = np.sqrt(np.mean((check[:, : p.nmotor] @ coeff - reference) ** 2, axis=0))
    gut_error = np.std(check[:, p.groups["GNG359"]] @ gut - distention)
    print("readout", rmse, "stretch", gut_error, gut, flush=True)
    return dict(
        adapter=ADAPTER,
        graph=g.id,
        model=MODEL,
        seed=seed,
        ports_sha256=fingerprint(p.manifest()),
        outputs=ACT,
        coefficients=coeff.tolist(),
        gut=gut.tolist(),
        travel_map=travel.tolist(),
        synthetic_rmse=rmse.tolist(),
        stretch_error=float(gut_error),
        train=1024,
        test=256,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--backend", default="cuda", choices=["cpu", "cuda"])
    cli.add_argument("--output", type=Path, default=CALIBRATION)
    args = cli.parse_args()
    write_json(args.output, calibrate(args.backend))
