"""Match-independent geometric control features and external event supervision."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "out" / "supervised"
PITCH = np.array([105.3, 68], np.float32)
FPS = 25
STRIDE = 5


def load_external(number):
    folder = BASE / "external" / "data" / f"Sample_Game_{number}"
    stem = f"Sample_Game_{number}"
    tables = [pd.read_csv(folder / f"{stem}_RawTrackingData_{team}_Team.csv", skiprows=3,
                          header=None, dtype=np.float32) for team in ("Home", "Away")]
    frames = tables[0].iloc[:, 1].to_numpy(dtype=int)
    if not np.array_equal(frames, tables[1].iloc[:, 1].to_numpy(dtype=int)):
        raise ValueError("External team tracking frame alignment failed")
    if not np.all(np.diff(frames) == 1):
        raise ValueError("External tracking must be contiguous")
    n = frames[-1] + 1
    players = [table.iloc[:, 3:-2].to_numpy().reshape(len(frames), -1, 2) for table in tables]
    sizes = [a.shape[1] for a in players]
    xy = np.full((n, sum(sizes), 2), np.nan, np.float32)
    xy[frames] = np.concatenate(players, axis=1)
    ball = np.full((n, 2), np.nan, np.float32)
    ball[frames] = tables[0].iloc[:, -2:].to_numpy()
    periods = np.zeros(n, int)
    periods[frames] = tables[0].iloc[:, 0].to_numpy(dtype=int)
    teams = np.r_[np.zeros(sizes[0], int), np.ones(sizes[1], int)]
    events = pd.read_csv(folder / f"{stem}_RawEventsData.csv").fillna("")
    labels = event_labels(events, periods)
    return xy, ball, teams, periods, labels


def event_labels(events, periods):
    """Event-derived labels on OTHER matches; not frame-perfect corrected GT.

    Possession changes on controlled event starts, not opposing challenges.
    BALL OUT/SHOT OUT/GOAL end frames and foul/forced stops begin D; subsequent
    controlled events/set pieces resume play. Unknown period heads remain X.
    """
    labels = np.full(len(periods), 3, np.int8)
    for period in (1, 2):
        frames = np.flatnonzero(periods == period)
        if not len(frames):
            continue
        changes = []
        for _, event in events[events["Period"] == period].iterrows():
            kind, subtype = event["Type"], str(event["Subtype"])
            team = {"Home": 0, "Away": 1}.get(event["Team"])
            start, end = int(event["Start Frame"]), int(event["End Frame"])
            end = max(start, end)
            if team is not None and kind in ("PASS", "SHOT", "RECOVERY", "SET PIECE", "BALL LOST", "BALL OUT"):
                changes.append((start, 1, team))
            stop = kind == "BALL OUT" or (kind == "SHOT" and ("OUT" in subtype or "GOAL" in subtype))
            stop |= kind == "BALL LOST" and any(word in subtype for word in ("FORCED", "END HALF", "OFFSIDE"))
            stop |= kind == "CHALLENGE" and "FAULT" in subtype
            if stop:
                changes.append((end, 0, 2))
            if kind == "FAULT RECEIVED":
                changes.append((start, 2, 2))
        changes.sort()
        state, previous = 3, frames[0]
        for frame, _, new_state in changes:
            frame = int(np.clip(frame, frames[0], frames[-1] + 1))
            labels[previous:frame] = state
            state, previous = new_state, frame
        labels[previous:frames[-1] + 1] = state
    return labels


def observation_noise(xy, ball, seed, gap_profile=None):
    """Fixed simulated camera gaps on external matches, independent of labels."""
    rng = np.random.default_rng(seed)
    positions, observed_ball = xy.copy(), ball.copy()
    # Roughly 40% missing ball observations, with temporally contiguous gaps.
    if gap_profile is None:
        block = rng.random((len(ball) + 24) // 25) < 0.40
        missing = np.repeat(block, 25)[:len(ball)]
    else:
        offset = int(rng.integers(len(gap_profile)))
        missing = gap_profile[(np.arange(len(ball)) + offset) % len(gap_profile)]
    observed_ball[missing] = np.nan
    player_blocks = rng.random(((len(ball) + 24) // 25, xy.shape[1])) < 0.12
    positions[np.repeat(player_blocks, 25, axis=0)[:len(ball)]] = np.nan
    positions += rng.normal(0, [0.2 / 105.3, 0.2 / 68], positions.shape).astype(np.float32)
    return positions, observed_ball


def previous_value(values, known):
    indexes = np.maximum.accumulate(np.where(known, np.arange(len(values)), -1))
    return np.where(indexes >= 0, values[np.maximum(indexes, 0)], 0)


def control_features(xy, ball, teams, periods=None):
    """Symmetric team features, no identities, no Smart Tagging or human GT.

    Computed at 25 Hz then sampled at 5 Hz; output columns are in team-swap pairs.
    """
    n = len(ball)
    if periods is None:
        periods = np.ones(n, int)
    visible = np.isfinite(ball).all(axis=1)
    ball_m = ball * PITCH
    delta = (xy - ball[:, None]) * PITCH
    distance = np.linalg.norm(delta, axis=2)
    distance = np.where(np.isfinite(distance), distance, np.inf)
    # Positions are used to estimate speed consistently across both providers.
    speed = np.linalg.norm(np.diff(xy, axis=0, prepend=xy[:1]) * PITCH, axis=2) * FPS
    ball_speed = np.linalg.norm(np.diff(ball_m, axis=0, prepend=ball_m[:1]), axis=1) * FPS
    ball_speed = np.clip(np.nan_to_num(ball_speed), 0, 45)
    groups, names, paired = [], [], []
    for team in (0, 1):
        slots = np.flatnonzero(teams == team)
        order = np.argsort(distance[:, slots], axis=1)
        nearest = slots[order[:, 0]]
        d = np.sort(distance[:, slots], axis=1)
        rows = np.arange(n)
        closest_speed = np.nan_to_num(speed[rows, nearest])
        closest_delta = np.nan_to_num(delta[rows, nearest])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median_speed = np.nanmedian(speed[:, slots], axis=1)
            centroid = np.nanmean(xy[:, slots], axis=1)
            spread = np.nanstd(xy[:, slots], axis=1)
        part = np.column_stack([
            np.minimum(d[:, 0], 30) / 30, np.minimum(d[:, 1], 30) / 30,
            np.minimum(d[:, 2], 30) / 30,
            np.clip(closest_delta[:, 0], -30, 30) / 30,
            np.clip(closest_delta[:, 1], -30, 30) / 30,
            np.clip(closest_speed, 0, 12) / 12,
            np.clip(np.nan_to_num(median_speed), 0, 12) / 12,
            (d < 2).sum(1) / 3, (d < 5).sum(1) / 5,
            np.isfinite(xy[:, slots, 0]).sum(1) / 11,
            np.nan_to_num(centroid[:, 0], nan=.5), np.nan_to_num(centroid[:, 1], nan=.5),
            np.nan_to_num(spread[:, 0]), np.nan_to_num(spread[:, 1]),
        ]).astype(np.float32)
        groups.append(part)
    width = groups[0].shape[1]
    columns = [groups[0], groups[1]]
    paired.extend(zip(range(width), range(width, 2 * width)))
    names += [f"team{team}_{i}" for team in (0, 1) for i in range(width)]
    close_h = np.exp(-np.minimum(np.min(distance[:, teams == 0], axis=1), 30) / 2)
    close_a = np.exp(-np.minimum(np.min(distance[:, teams == 1], axis=1), 30) / 2)
    seen_control = visible & (np.maximum(close_h, close_a) > np.exp(-1)) & (np.abs(close_h - close_a) > 0.15)
    home_control = previous_value((close_h > close_a).astype(float), seen_control)
    away_control = previous_value((close_a > close_h).astype(float), seen_control)
    # Break causal control memory at half boundaries and long empty-video gaps.
    edges = np.flatnonzero(periods[1:] != periods[:-1]) + 1
    for edge in edges:
        future = np.flatnonzero(seen_control[edge:])
        stop = edge + future[0] if len(future) else n
        home_control[edge:stop] = 0
        away_control[edge:stop] = 0
    pair_core = np.column_stack([close_h, close_a, home_control, away_control])
    offset = sum(a.shape[1] for a in columns)
    paired += [(offset, offset + 1), (offset + 2, offset + 3)]
    columns.append(pair_core)
    names += ["contact_home", "contact_away", "last_control_home", "last_control_away"]
    # Multi-scale temporal evidence helps the tree model as well as the TCN.
    for seconds in (0.4, 1.0, 2.0):
        window = max(1, round(seconds * FPS))
        smooth = uniform_filter1d(pair_core.astype(float), window, axis=0, mode="nearest")
        offset = sum(a.shape[1] for a in columns)
        paired += [(offset, offset + 1), (offset + 2, offset + 3)]
        columns.append(smooth)
        names += [f"contact_window_{seconds}_{i}" for i in range(4)]
    previous = np.maximum.accumulate(np.where(visible, np.arange(n), -1))
    age = np.minimum((np.arange(n) - previous) / FPS, 10) / 10
    bounds = np.minimum.reduce([np.nan_to_num(ball[:, 0]), 1 - np.nan_to_num(ball[:, 0]),
                                np.nan_to_num(ball[:, 1]), 1 - np.nan_to_num(ball[:, 1])])
    global_features = np.column_stack([visible, age, ball_speed / 45,
        np.nan_to_num(ball[:, 0], nan=0.5), np.nan_to_num(ball[:, 1], nan=0.5),
        np.clip(bounds, -0.2, 0.5), uniform_filter1d(visible.astype(float), 51, mode="nearest")])
    columns.append(global_features)
    names += ["ball_visible", "missing_age", "ball_speed", "ball_x", "ball_y", "boundary", "visibility_2s"]
    features = np.nan_to_num(np.column_stack(columns), posinf=1, neginf=-1).astype(np.float32)
    swap = np.arange(features.shape[1])
    for a, b in paired:
        swap[a], swap[b] = b, a
    return features, swap, names


def prepare():
    from mtah_2027.atd import load
    from mtah_2027.multimodal import baseline_module
    BASE.mkdir(parents=True, exist_ok=True)
    metadata = {}
    target_tracking = load()
    active = baseline_module().mascara_evaluada(target_tracking.n_frames)
    # Automatic missingness only, never target possession labels.
    gap_profile = ~target_tracking.balon_visible[active]
    gap_edges = np.flatnonzero(np.diff(np.r_[False, gap_profile, False]))
    durations = (gap_edges[1::2] - gap_edges[::2]) / FPS
    metadata["unlabelled_gap_profile"] = {
        "fraction_missing": float(gap_profile.mean()),
        "duration_quantiles_50_90_95_99_seconds": np.quantile(durations, [.5,.9,.95,.99]).tolist(),
        "source": "automatic ball visibility in published playable blocks; no target labels"}
    np.savez_compressed(BASE / "gap_profile.npz", missing=gap_profile)
    for number in (1, 2):
        cache = BASE / f"game{number}_features.npz"
        xy, ball, teams, periods, labels = load_external(number)
        clean, swap, names = control_features(xy, ball, teams, periods)
        observations = [clean]
        for seed in (101 + number, 201 + number):
            noisy_xy, noisy_ball = observation_noise(xy, ball, seed, gap_profile)
            noisy, _, _ = control_features(noisy_xy, noisy_ball, teams, periods)
            observations.append(noisy)
        frames = np.arange(0, len(ball), STRIDE)
        np.savez_compressed(cache, x=np.stack([view[frames] for view in observations]),
                            y=labels[frames], full_labels=labels, periods=periods[frames],
                            frames=frames, swap=swap)
        metadata[str(number)] = {"frames": len(ball), "feature_count": len(names),
            "views": len(observations), "labels": {c: int((labels == i).sum()) for i, c in enumerate("HADX")},
            "supervision": "Labels derived from events of a different match, not corrected frame GT"}
        print(f"Prepared external game {number}: {metadata[str(number)]}", flush=True)
    (BASE / "features_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    prepare()
