"""Ball-free stoppage expert fused with frozen Motion/PathCRF team predictions.

Selection uses external game 3 only. No challenge labels or reports are read.
The original Motion outputs and weights are never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import savgol_filter
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "out/dead_fusion"
FPS = 5
PITCH = np.array([105.3, 68.])


def runs(values):
    edges = np.flatnonzero(np.r_[True, values[1:] != values[:-1], True])
    return zip(edges[:-1], edges[1:])


def dedupe(xy, teams, radius=.4):
    """Remove coincident same-team detections, retaining the first observed slot."""
    xy = xy.copy()
    for j in range(xy.shape[1]):
        earlier = np.flatnonzero(teams[:j] == teams[j])
        if len(earlier):
            d = np.linalg.norm((xy[:, earlier] - xy[:, j:j+1]) * PITCH, axis=2)
            xy[(d < radius).any(1), j] = np.nan
    return xy


def camera_view(xy, counts, seed):
    """Spatially correlated dropout in 10-second blocks, without using labels."""
    rng = np.random.default_rng(seed)
    result = xy.copy()
    for a in range(0, len(xy), 50):
        block = result[a:a+50]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            center = np.nanmedian(block[..., 0], axis=1)
        distance = np.abs(block[..., 0] - center[:, None])
        order = np.argsort(np.nan_to_num(distance, nan=np.inf), axis=1)
        k = int(np.clip(rng.choice(counts), 8, 22))
        rows = np.arange(len(block))[:, None]
        block[rows, order[:, k:]] = np.nan
    return result


def player_features(xy, teams, periods):
    """Symmetric population movement/shape plus 1--32s offline context at 5Hz.

    Missing coordinates are interpolated only for the derivative calculation;
    an observation and both derivative endpoints are required for valid speed.
    No ball coordinates, visibility, identities or target labels are features.
    """
    xy = dedupe(xy, teams)
    n = len(xy)
    vector = np.full_like(xy, np.nan)
    for a, b in runs(periods):
        if periods[a] == 0 or b-a < 5:
            continue
        for j in range(xy.shape[1]):
            observed = np.isfinite(xy[a:b, j]).all(1)
            if observed.sum() < 5:
                continue
            t = np.arange(b-a)
            coords = np.column_stack([np.interp(t, t[observed], xy[a:b, j, k][observed]) for k in (0, 1)])
            velocity = savgol_filter(coords * PITCH, 5, 2, deriv=1, delta=1/FPS, axis=0)
            valid = observed & observed[np.maximum(t-2, 0)] & observed[np.minimum(t+2, b-a-1)]
            valid &= np.linalg.norm(velocity, axis=1) <= 12
            vector[a:b, j] = np.where(valid[:, None], velocity, np.nan)
    speed = np.linalg.norm(vector, axis=2)
    available = np.isfinite(speed)
    count = np.maximum(available.sum(1), 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(speed, axis=1)
        median = np.nanmedian(speed, axis=1)
        high = np.nanquantile(speed, .9, axis=1)
        team_mean = np.column_stack([np.nanmean(speed[:, teams == k], axis=1) for k in (0, 1)])
        slow, fast = np.nanmin(team_mean, axis=1), np.nanmax(team_mean, axis=1)
        spread = np.nanstd(xy * PITCH, axis=1)
        centroid = np.nanmean(xy * PITCH, axis=1)
        direction = vector / np.maximum(speed[..., None], .5)
        synchrony = np.linalg.norm(np.nanmean(direction, axis=1), axis=1)
        movement = np.linalg.norm(np.nanmean(vector, axis=1), axis=1)
    visible = np.isfinite(xy).all(2)
    seen = np.maximum(visible.sum(1), 1)
    x, y = xy[..., 0], xy[..., 1]
    area = ((x < 16.5/PITCH[0]) | (x > 1-16.5/PITCH[0])) & (np.abs(y-.5) < 20.16/68)
    touchline = (y < 3/68) | (y > 1-3/68)
    endline = (x < 5/PITCH[0]) | (x > 1-5/PITCH[0])
    raw = np.column_stack([mean, median, high, slow, fast, synchrony, movement,
        *[(available & (speed < threshold)).sum(1)/count for threshold in (.5, 1, 2, 3)],
        spread, np.abs(centroid - PITCH/2), area.sum(1)/seen,
        touchline.sum(1)/seen, endline.sum(1)/seen]).astype(np.float32)
    raw = np.nan_to_num(raw)
    output = np.zeros((n, raw.shape[1]*25), np.float32)
    for a, b in runs(periods):
        if periods[a] == 0:
            continue
        part = raw[a:b]
        columns = [part]
        for seconds in (1, 2, 4, 8, 16, 32):
            width = seconds*FPS+1
            cumulative = np.vstack([np.zeros((1, part.shape[1])), np.cumsum(part, axis=0, dtype=np.float64)])
            t = np.arange(len(part))
            lo, hi = np.maximum(0, t-width+1), np.minimum(len(part), t+width)
            past = (cumulative[t+1]-cumulative[lo])/(t+1-lo)[:, None]
            future = (cumulative[hi]-cumulative[t])/(hi-t)[:, None]
            centered = uniform_filter1d(part, width | 1, axis=0, mode="nearest")
            columns.extend([past, future, centered, future-past])
        output[a:b] = np.column_stack(columns)
    assert np.isfinite(output).all()
    return output


def prepare():
    from mtah_2027.atd import load
    from mtah_2027.possession_graph import target_periods
    from mtah_2027.possession_features import load_external, observation_noise
    from mtah_2027.control_data import load_third
    BASE.mkdir(parents=True, exist_ok=True)
    tr = load()
    target_period = target_periods(tr)[::5]
    target_xy = dedupe(tr.xy[::5], tr.equipo)
    counts = np.isfinite(target_xy[target_period > 0]).all(2).sum(1)
    counts = counts[counts >= 8]
    target = player_features(target_xy, tr.equipo, target_period)
    np.savez_compressed(BASE/"target.npz", x=target, periods=target_period, n=len(tr.xy))
    with np.load(ROOT/"out/supervised/gap_profile.npz") as z:
        gaps = z["missing"]
    for number in (1, 2, 3):
        xy, ball, teams, periods, labels = load_third() if number == 3 else load_external(number)
        small, period = xy[::5], periods[::5]
        views = [player_features(small, teams, period),
                 player_features(camera_view(small, counts, 1000+number), teams, period)]
        # Match the existing Motion validation corruptions exactly.
        for view in (1, 2):
            noisy, _ = observation_noise(xy, ball, 100*view+1+number, gaps)
            views.append(player_features(noisy[::5], teams, period))
        np.savez_compressed(BASE/f"game{number}.npz", x=np.stack(views),
            periods=period, y=labels[::5], full_labels=labels)
        print(f"Prepared external game {number}: {views[0].shape[1]} ball-free features", flush=True)
    (BASE/"data_manifest.json").write_text(json.dumps({"source": "external Metrica games 1/2/3",
        "target_usage": "automatic unlabelled player visibility for camera augmentation",
        "features": target.shape[1], "sample_hz": FPS, "no_target_labels": True,
        "implementation": "adaptation of exp-019/021 notes; original teammate scripts absent"}, indent=2))


def load_game(number):
    with np.load(BASE/f"game{number}.npz") as z:
        return {key: z[key] for key in z.files}


def fit(games):
    from xgboost import XGBClassifier
    x, y = [], []
    for game in games:
        valid = (game["y"] < 3) & (game["periods"] > 0)
        for view in range(len(game["x"])):
            x.append(game["x"][view, valid][::2])
            y.append((game["y"][valid][::2] == 2).astype(np.int8))
    model = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=.05,
        min_child_weight=20, subsample=.8, colsample_bytree=.8, reg_lambda=5,
        tree_method="hist", n_jobs=6, random_state=230, eval_metric="logloss")
    model.fit(np.concatenate(x), np.concatenate(y))
    return model


def decode_dead(dead, periods, temperature=.3, bias=-.5, minimum=20):
    """Two-state HSMM: one live state, a mandatory 4s dead chain, then a tail.

    Entry prior: one stoppage/minute. Mean dead duration: 15s. This separates
    live/dead evidence from team confidence, as the teammate's corrected HMM.
    """
    if minimum < 1:
        raise ValueError("minimum must be positive")
    result = np.zeros(len(dead), bool)
    p = expit(logit(np.clip(dead, 1e-5, 1-1e-5))/temperature + bias)
    enter = 1/(60*FPS)
    leave = 1/max(1., 15*FPS-minimum)
    for a, b in runs(periods):
        if periods[a] == 0:
            continue
        costs = -np.log(np.clip(np.column_stack([1-p[a:b], p[a:b]]), 1e-8, 1))
        values = np.full(minimum+1, np.inf)
        values[0], values[1] = costs[0]
        back = np.zeros((b-a, minimum+1), np.int16)
        for t in range(1, b-a):
            new = np.full_like(values, np.inf)
            live = [values[0]-np.log1p(-enter), values[-1]-np.log(leave)]
            best = int(np.argmin(live))
            new[0] = live[best]+costs[t, 0]
            back[t, 0] = minimum if best else 0
            new[1] = values[0]-np.log(enter)+costs[t, 1]
            if minimum > 1:
                new[2:] = values[1:-1]+costs[t, 1]
                back[t, 2:] = np.arange(1, minimum)
            stay = values[-1]-np.log1p(-leave)+costs[t, 1]
            if stay < new[-1]:
                new[-1], back[t, -1] = stay, minimum
            values = new
        state = minimum if values[minimum] < values[0] else 0
        result[b-1] = state > 0
        for t in range(b-a-1, 0, -1):
            state = int(back[t, state])
            result[a+t-1] = state > 0
    return result


def fuse_labels(base_labels, probability, dead_probability, periods, boundary, weight, temperature, bias,
                mode="blend"):
    """Preserve every original H/A decision on frames that remain live."""
    from mtah_2027.possession_models import decode
    if weight == 0:
        return base_labels.copy()
    dead = expit((1-weight)*logit(np.clip(probability[:, 2], 1e-5, 1-1e-5))
                 + weight*logit(np.clip(dead_probability, 1e-5, 1-1e-5)))
    mask = decode_dead(dead, periods, temperature, bias)
    if mode in ("rescue", "extend"):
        if mode == "extend":
            # An expert episode may extend an existing stop by up to five seconds,
            # but cannot create an isolated stop or bridge a period boundary.
            for a, b in runs(periods):
                if periods[a] == 0:
                    continue
                for lo, hi in runs(mask[a:b]):
                    if not mask[a+lo]:
                        continue
                    left, right = max(a, a+lo-25), min(b, a+hi+25)
                    if not (base_labels[left:right] == 2).any():
                        mask[a+lo:a+hi] = False
        mask |= base_labels == 2
    conditional = probability[:, :2]/np.maximum(probability[:, :2].sum(1, keepdims=True), 1e-8)
    latent = decode(np.column_stack([conditional, np.full(len(conditional), 1e-8)]), periods, 3., boundary)
    result = np.where(base_labels < 2, base_labels, latent).astype(np.int8)
    result[mask] = 2
    result[periods == 0] = 3
    return result


def summarize(truth, predicted):
    from mtah_2027.possession_models import official_metrics
    score = official_metrics().evaluate(truth, predicted)
    valid = truth < 3
    result = {k: float(score[k]) for k in ("spell_f1_mean", "macro_f1", "accuracy")}
    for label, name in enumerate("HAD"):
        tp = ((truth == label) & (predicted == label)).sum()
        precision = tp/max(1, ((predicted == label) & valid).sum())
        recall = tp/max(1, (truth == label).sum())
        result[f"{name}_precision"] = float(precision)
        result[f"{name}_recall"] = float(recall)
        result[f"{name}_f1"] = float(2*precision*recall/max(1e-10, precision+recall))
    return result


def train():
    from mtah_2027.motion_possession import calibrated
    from mtah_2027.duration_decode import semimarkov
    games = [load_game(i) for i in (1, 2, 3)]
    model = fit(games[:2])
    model.save_model(BASE/"validation.ubj")
    game = games[2]
    specialist = [model.predict_proba(game["x"][i])[:, 1] for i in (0, 2, 3)]
    with np.load(ROOT/"out/motion/validation_60.npz") as z:
        prob, boundaries = z["probabilities"], z["boundaries"]
    config = json.loads((ROOT/"out/motion/selection.json").read_text())
    choice = config["selected"]
    probabilities, baselines = [], []
    for view, name in enumerate(("clean", "noise1", "noise2")):
        with np.load(ROOT/f"out/structured/graph_external_{name}.npz") as z:
            p = calibrated(prob[view], z["probabilities"], z["quality"],
                choice["fusion"]["graph_weight"], choice["fusion"]["dead_logit_bias"])
        probabilities.append(p)
        baselines.append(semimarkov(p, game["periods"], choice["decoder"]["penalty"],
            choice["decoder"]["duration_weight"], config["duration_prior"], boundaries[view]))
    configs = [{"weight": 0., "temperature": .3, "bias": -.5}]
    configs += [{"weight": w, "temperature": t, "bias": b}
                for w in (.25, .5, .75, 1.) for t in (.3, 1.) for b in (-.5, 0., .5)]
    configs += [{"weight": 1., "temperature": .3, "bias": float(-logit(threshold)/.3), "mode": mode}
                for mode in ("rescue", "extend") for threshold in (.5, .7, .85, .95, .975, .99)]
    trials = []
    for candidate in configs:
        scores = []
        for view in range(3):
            predicted = fuse_labels(baselines[view], probabilities[view], specialist[view],
                game["periods"], boundaries[view], **candidate)
            scores.append(summarize(game["full_labels"], np.repeat(predicted, 5)[:len(game["full_labels"])]))
        aggregate = {key: float(np.mean([s[key] for s in scores])) for key in scores[0]}
        trial = {"config": candidate, "mean": aggregate, "views": scores}
        trials.append(trial)
        print(json.dumps({"external_trial": candidate, "metrics": aggregate}), flush=True)
    reference = trials[0]["mean"]
    # No sacrifices on the external mean of spellF1, macroF1, H/A F1 or D precision.
    constraints = ("spell_f1_mean", "macro_f1", "H_f1", "A_f1", "D_precision")
    eligible = [t for t in trials[1:] if t["mean"]["D_recall"] > reference["D_recall"]
                and all(t["mean"][k] >= reference[k] for k in constraints)]
    chosen = max(eligible, key=lambda t: t["mean"]["D_recall"]) if eligible else trials[0]
    selection = {"selected": chosen, "trials": trials, "constraints": list(constraints),
        "eligible_count": len(eligible), "validation_game": 3, "training_games": [1, 2],
        "no_target_labels": True, "selection_rule": "maximize D recall subject to external mean non-regression",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (BASE/"selection.json").write_text(json.dumps(selection, indent=2))
    final = fit(games)
    final.save_model(BASE/"selected.ubj")
    print("Frozen selection: "+json.dumps(chosen["config"]), flush=True)


def predict():
    import pandas as pd
    from xgboost import XGBClassifier
    from mtah_2027.motion_possession import calibrated
    from mtah_2027.multimodal import baseline_module, write_submission
    selection = json.loads((BASE/"selection.json").read_text())
    with np.load(BASE/"target.npz") as z:
        x, periods, n = z["x"], z["periods"], int(z["n"])
    model = XGBClassifier()
    model.load_model(BASE/"selected.ubj")
    specialist = model.predict_proba(x)[:, 1]
    with np.load(ROOT/"out/motion/probabilities.npz") as z:
        p, boundary = z["probabilities"], z["boundaries"]
    config = json.loads((ROOT/"out/motion/selection.json").read_text())["selected"]["fusion"]
    with np.load(ROOT/"out/structured/graph_target.npz") as z:
        p = calibrated(p, z["probabilities"], z["quality"], config["graph_weight"], config["dead_logit_bias"])
    previous_path = ROOT/"out/motion/results/motion_selected.csv"
    previous = pd.read_csv(previous_path).label.to_numpy()
    base = np.array(["HADX".index(c) for c in previous[::5]], np.int8)
    predicted = fuse_labels(base, p, specialist, periods, boundary, **selection["selected"]["config"])
    labels = np.array(list("HADX"))[np.repeat(predicted, 5)[:n]]
    baseline = baseline_module()
    labels[baseline.BLOQUES_EVALUADOS[1][0]:baseline.KICKOFFS_PUBLICADOS["2nd Half"]] = "D"
    labels[~baseline.mascara_evaluada(n)] = "X"
    # Preserve exact 25 Hz team decisions, including published frame boundaries.
    both_live = np.isin(labels, ["H", "A"]) & np.isin(previous, ["H", "A"])
    labels[both_live] = previous[both_live]
    if selection["selected"]["config"]["weight"] == 0:
        labels = previous.copy()
    hashes = {"dead_fused": write_submission(BASE/"results/dead_fused.csv", labels),
              "motion_reference": write_submission(BASE/"results/motion_reference.csv", previous)}
    np.savez_compressed(BASE/"probabilities.npz", specialist=specialist)
    manifest = {"hashes": hashes, "rows": n, "config": selection["selected"]["config"],
        "changed_H_to_A_or_A_to_H": int((labels[both_live] != previous[both_live]).sum()),
        "changed_frames": int((labels != previous).sum()),
        "reference_sha256": hashlib.sha256(previous_path.read_bytes()).hexdigest()}
    (BASE/"prediction_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "train", "predict"])
    args = parser.parse_args()
    {"prepare": prepare, "train": train, "predict": predict}[args.action]()
