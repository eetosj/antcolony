"""Paired open-loop interventions for the single-worker model."""

import numpy as np

from colony.world.compass import Compass, basis
from colony.world.model import SENSE, Act, Sense


def angular_error(x, y):
    return np.abs(np.rad2deg(np.angle(np.exp(1j * (x - y)))))


def pulses(graph, backend):
    net = Compass(graph, range(4), 0.01, backend=backend, noise=0)
    obs = np.zeros((4, len(SENSE)))
    history = []
    for t in range(330):
        if t == 40:
            obs[:2, 0] = obs[2:, 1] = [0.12, 2.0]
        if t == 105:
            obs[:, :2] = obs[:, 1::-1]
        if t == 170:
            obs.fill(0)
        if t == 200:
            obs[:2, 0] = obs[2:, 1] = [0.12, 2.0]
        if t == 230:
            net.intervene("receptors", enabled=False, channels=["trail_l", "trail_r"])
        if t == 275:
            net.intervene("receptors", enabled=False)
        actions, *_ = net.advance(obs)
        history.append(actions)
    u = np.stack(history)
    turn = u[:, :, Act.TURN]
    differential = turn[:, :2] - turn[:, 2:]
    sign = np.array([1, 1, -1, -1])
    onset = np.flatnonzero(np.all(turn[40:105] * sign > 0.05, axis=1))
    reversal = np.flatnonzero(np.all(turn[105:170] * sign < -0.05, axis=1))
    loss = float(np.max(abs(differential[199])))
    disconnected = float(np.max(abs(differential[274])))
    silent = float(np.max(abs(u[-1])))
    bounded = bool(np.isfinite(u).all() and np.max(abs(u)) <= 1)
    return dict(
        passed=bool(
            bounded
            and onset.size
            and reversal.size
            and reversal[0] < 25
            and loss < 0.02
            and disconnected < 0.02
            and silent < 0.01
        ),
        onset=int(onset[0] + 1) if onset.size else None,
        reversal=int(reversal[0] + 1) if reversal.size else None,
        cue_loss=loss,
        trail_cut=disconnected,
        sensory_silence=silent,
        bounded=bounded,
        turns=turn.tolist(),
    )


def darkness(graph, backend, seed, *, out=None):
    """Only yaw, speed and an egocentric distant cue are ever supplied to the model.

    The reference integrates the same noisy local motion signals independently.
    Different phases and mirrored motions share one batch. The last two columns
    have the yaw channel removed during darkness.
    """
    net = Compass(graph, range(4), 0.01, backend=backend, noise=0)
    rng = np.random.default_rng(seed)
    obs = np.zeros((4, len(SENSE)))
    sign = np.array([1, -1, 1, -1])
    angle = np.zeros(4)
    reference = np.zeros(4)
    noisy_path, path = np.zeros((2, 2)), np.zeros((2, 2))
    peak = []
    activity = []
    rates = []
    p = net.ports
    groups = ["EPG", "PEN_a(PEN1)", "PEN_b(PEN2)", "PEG", "Delta7", "PFNd", "hDeltaB", "PFL3"]
    for t in range(8900):
        # Cue-driven rotation, dark rotation both ways, dark hold, conflict.
        yaw = 1.2 if t < 300 else 1.4 if t < 630 else -0.95 if t < 1000 else 0
        angle += sign * yaw * 0.01
        visible = t < 300 or t >= 8600
        landmark = None
        if visible:
            landmark = -angle + rng.normal(0, 0.04, 4)
            if t >= 8600:
                landmark -= sign * np.pi / 2
        moving = 300 <= t < 1000
        noisy_yaw = sign * yaw
        if moving:
            noisy_yaw += np.tile(rng.normal(0, 0.075, 2), 2)
        obs[:, Sense.SELF_YAW] = noisy_yaw
        if not visible:
            obs[2:, Sense.SELF_YAW] = 0
        speed = 16 + np.tile(rng.normal(0, 0.4, 2), 2) if moving else np.zeros(4)
        obs[:, Sense.SELF_SPEED] = speed
        reference += noisy_yaw * 0.01
        if moving:
            path += 0.16 * basis(angle[:2])
            noisy_path += 0.01 * speed[:2, None] * basis(reference[:2])
        _, _, y, _ = net.advance(obs, landmark=landmark)
        decoded = y[:, p.groups["EPG"]] @ p.decode
        activity.append(y[:, p.groups["EPG"]].copy())
        phi = np.arctan2(decoded[:, 1], decoded[:, 0])
        target = angle if t < 8600 else angle + sign * np.pi / 2
        peak.append([*target, *phi, *np.linalg.norm(decoded, axis=1)])
        if t % 10 == 9:
            rates.append(np.concatenate([y[0, p.groups[k]] for k in groups]))
        if t == 999:
            # Offline comparison, never used for steering.
            fc = net._distance[:2] @ net.travel_map
            decoded_path = -fc @ np.linalg.pinv(p.columns.T)
            neural_error = np.linalg.norm(path - decoded_path, axis=1)
            reference_error = np.linalg.norm(path - noisy_path, axis=1)
    rows = np.array(peak)
    if out is not None:
        np.savez_compressed(
            out / "compass.npz",
            rates=np.stack(activity),
            target=rows[:, :4],
            ids=graph.arrays["ids"][p.probes[p.groups["EPG"]]],
        )
    err = angular_error(rows[:, :4], rows[:, 4:8])
    tracking = float(np.median(err[40:300, :2]))
    dark = float(np.median(err[300:1000, :2]))
    cut = float(np.median(err[300:1000, 2:]))
    drift = float(np.max(angular_error(rows[1099:8600, 4:6], rows[1099, 4:6])))
    restored = float(np.max(err[8799, :2]))
    amps = np.asarray(rates)
    group_ranges = {}
    j = 0
    for name in groups:
        size = p.groups[name].stop - p.groups[name].start
        values = amps[:, j : j + size]
        group_ranges[name] = dict(
            min=float(values.min()),
            max=float(values.max()),
            median_range=float(np.median(np.ptp(values, axis=0))),
        )
        j += size
    strength = float(np.min(rows[40:, 8:10]))
    return dict(
        passed=bool(
            max(tracking, dark, drift, restored) < 15
            and cut > dark + 20
            and strength > 0.2
            and np.isfinite(amps).all()
        ),
        tracking_deg=tracking,
        dark_deg=dark,
        yaw_cut_deg=cut,
        hold_drift_deg=drift,
        recovered_deg=restored,
        minimum_first_harmonic=strength,
        responses=group_ranges,
        path_mm=path.tolist(),
        neural_path_error_mm=neural_error.tolist(),
        noisy_reference_error_mm=reference_error.tolist(),
        samples="Every tenth tick from 10. Four targets, four EPG phases in radians, four harmonic amplitudes.",
        history=rows[9::10].tolist(),
    )
