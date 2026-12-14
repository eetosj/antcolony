"""Paired engineering controls for transient motor decoding in independent worlds."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from colony import Graph
from colony.graphs import ROOT
from colony.protocols import write_json
from colony.world.arenas import corridor, score_fork
from colony.world.model import F, Sense
from colony.world.neural import CHANNELS, Neural

# Same empirical network and starting states for each candidate. Do not select
# motor gains against the later colony endpoints.
TRIALS = {
    "settled": {"path": "settled"},
    "transient": {},
    "reduced_yaw": {"max_yaw": 4.5},
    "longer_reach": {"max_yaw": 5.5, "lateral": 0.85, "forward": 3.6},
    "disconnected": {"max_yaw": 5.5, "lateral": 0.85, "forward": 3.6, "disconnected": True},
}


def run(graph, backend, params, seed, workers, steps):
    options = dict(params)
    path = ROOT / "scenarios" / options.pop("path", "readouts") / (graph.key + ".json")
    disconnected = options.pop("disconnected", False)
    worlds = [
        corridor(seed + i, 1 if i % 2 == 0 else -1, True, physics=options) for i in range(workers)
    ]
    network = Neural(graph, range(workers), 0.01, seed=seed, backend=backend, calibration=path)
    if disconnected:
        network.intervene("receptors", enabled=False, channels=["trail_l", "trail_r"])
    frames = []
    for _ in range(steps):
        observed = np.concatenate([w.observe() for w in worlds], axis=0)
        commands, *_ = network.advance(observed)
        frames.append(
            np.concatenate(
                [w.step(commands[i : i + 1], events=False).frames[0] for i, w in enumerate(worlds)],
                axis=0,
            )
        )
    data = np.stack(frames)
    trials = []
    for i, w in enumerate(worlds):
        frame = data[:, i, :]
        branch, t = score_fork(frame[:, None, :], "symmetric30", 1 if i % 2 == 0 else -1)
        first = np.flatnonzero(frame[:, F.FOOD])
        trials.append(
            {
                "seed": seed + i,
                "arm": branch,
                "choice": t,
                "first_food_tick": int(first[0] + 1) if len(first) else None,
                "intake": float(frame[-1, F.VOLUME]),
                "saturated_turn_share": float(np.mean(np.abs(frame[:, F.TURN]) > 0.999)),
                "contacts": int(np.count_nonzero(frame[:, F.WALL])),
            }
        )
    counts = {
        k: sum(r["arm"] == k for r in trials)
        for k in ("first", "second", "return", "missed", "timeout")
    }
    return dict(
        counts=counts,
        arrived=sum(r["first_food_tick"] is not None for r in trials),
        intake=sum(r["intake"] > 0 for r in trials),
        turn_saturation=float(np.mean([r["saturated_turn_share"] for r in trials])),
        trials=trials,
        parameters=params,
    )


def pulses(graph, backend, seed, workers):
    # Identical private initial states and no tonic asymmetry for paired controls.
    brain = Neural(graph, range(workers), 0.01, seed=seed, noise=0, backend=backend)
    delay = brain.delay
    history = []
    for t in range(200):
        obs = np.zeros((workers, len(Sense)), np.float64)
        if 20 <= t < 60:
            obs[::2, Sense.TRAIL_L] = 1.0
            obs[1::2, Sense.TRAIL_R] = 1.0
        elif 60 <= t < 100:
            obs[::2, Sense.TRAIL_R] = 1.0
            obs[1::2, Sense.TRAIL_L] = 1.0
        elif t == 120:
            brain.intervene("receptors", enabled=False)
        actions, x, y, z = brain.advance(obs)
        history.append(
            dict(
                tick=t + 1,
                inputs=x[:2].tolist(),
                readings=y[:2].tolist(),
                preclamp=z[:2].tolist(),
                actions=actions[:2].tolist(),
            )
        )
    curve = np.array([step["actions"] for step in history])
    differential = curve[:, 0, 1] - curve[:, 1, 1]

    def crossing(start, sign):
        result = np.flatnonzero(sign * differential[start:] > 0.1)
        return int(result[0] + 1) if len(result) else None

    if np.max(np.abs(differential[: 20 + delay])) > 1e-10:
        raise AssertionError("Unexpected pre-stimulus laterality")
    return dict(
        input_delay_ticks=delay,
        pulse_onset_command_delay=crossing(20, 1),
        reversal_command_delay=crossing(60, -1),
        cue_loss_difference_after_20_ticks=float(abs(differential[119])),
        max_command_after_80_silent_ticks=float(np.max(np.abs(curve[-1]))),
        probes=brain.ports.labels,
        channels=CHANNELS,
        history=history,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--graph", choices=["male", "fafb"], default="male")
    cli.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    cli.add_argument("--workers", type=int, default=32)
    cli.add_argument("--seed", type=int, default=13501)
    cli.add_argument("--steps", type=int, default=600)
    cli.add_argument("--output", type=Path, required=True)
    opt = cli.parse_args()
    g = Graph(opt.graph)
    report = dict(
        graph=g.id,
        workers=opt.workers,
        steps=opt.steps,
        seed=opt.seed,
        backend=opt.backend,
        pulses=pulses(g, opt.backend, opt.seed, opt.workers),
        trials={},
    )
    for name, p in TRIALS.items():
        result = run(g, opt.backend, p, opt.seed, opt.workers, opt.steps)
        print(
            g.key, name, result["counts"], result["intake"], result["turn_saturation"], flush=True
        )
        report["trials"][name] = result
    write_json(opt.output, report)
