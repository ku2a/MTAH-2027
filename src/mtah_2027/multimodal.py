"""Reproducible ablations. Generation never reads human ground truth.

Only the separate 'score' command invokes the official evaluator. We do not
select parameters or overwrite the user's submission using those scores.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import importlib.metadata
import json
import subprocess
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d

from mtah_2027.atd import load

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "out" / "multimodal"
CONFIG = {
    "seed": 0, "fps": 25, "temporal_penalty": 5.0,
    "distance_scale_metres": 2.0, "tag_evidence_weight": 0.55,
    "dead_prior_weight": 0.5, "learned_dead_weight": 0.5,
    "whistle_weight": 0.2, "pca_components": 32,
    "logistic_C": 0.1, "pseudo_train_fraction": 0.7,
    "purge_seconds": 5, "pseudo_class_purity": 0.95,
    "variants": ["baseline_preserved", "tracking_states", "tracking_audio",
                 "fusion_global", "fusion_field"],
    "selection": "No tuning or model selection on public ground truth",
    "target_spell_f1": 0.75,
}


def baseline_module():
    spec = importlib.util.spec_from_file_location("original_baseline", ROOT / "scripts" / "generate_submission.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def baseline(tracking):
    module = baseline_module()
    closest = tracking.mas_cercano_al_balon()
    labels = np.full(tracking.n_frames, "D", dtype="<U1")
    valid = closest >= 0
    labels[valid] = np.where(tracking.es_local[closest[valid]], "H", "A")
    labels = module.confirmar_cambios_equipo(module.suavizar(labels, module.RADIO_SUAVIZADO),
                                            module.FRAMES_CONFIRMACION_CAMBIO)
    restarts = module.cargar_reanudaciones(module.SMART_TAGGING_PATH)
    dead, _ = module.detectar_balon_parado(tracking, restarts)
    labels[dead] = "D"
    evaluated = module.mascara_evaluada(tracking.n_frames)
    labels[~evaluated] = "X"
    return labels, dead, evaluated


def tag_evidence(tracking):
    """Automatic attacking phase teams; defending phase teams are inverted."""
    votes = np.zeros((tracking.n_frames, 2), np.float32)
    path = ROOT / "raw" / "tactical" / "BAR-ATH_tactical_smart_tagging.xml"
    attack = {"BUILD UP", "PROGRESSION", "ATTACKING TRANSITION", "CREATING CHANCES",
              "LONG BALL", "BALL IN FINAL THIRD", "BALL IN THE BOX", "PLAYERS IN THE BOX"}
    defence = {"DEFENDING IN MIDDLE THIRD", "DEFENDING IN DEFENSIVE THIRD",
               "DEFENDING IN ATTACKING THIRD", "DEFENSIVE TRANSITION"}
    for item in ET.parse(path).iter("instance"):
        code = item.findtext("code", "").strip().upper()
        if code not in attack | defence:
            continue
        tags = {x.findtext("group"): x.findtext("text") for x in item.findall("label")}
        team = tags.get("Team")
        if team not in tracking.nombres:
            continue
        index = tracking.nombres.index(team)
        if code in defence:
            index = 1 - index
        start = max(0, round(float(item.findtext("start")) * 25))
        end = min(tracking.n_frames, round(float(item.findtext("end")) * 25))
        votes[start:end, index] += 1
    total = votes.sum(1)
    evidence = np.divide(votes, total[:, None], out=np.full_like(votes, 0.5), where=total[:, None] > 0)
    return evidence, total > 0


def tracking_inputs(tracking):
    distances = tracking.distancia_al_balon()
    distances = np.where(np.isfinite(distances), distances, np.inf)
    home = np.min(distances[:, tracking.es_local], axis=1)
    away = np.min(distances[:, tracking.es_visitante], axis=1)
    visible = np.isfinite(home) & np.isfinite(away)
    # Missing observations are neutral, rather than a claim that the ball is dead.
    delta = np.where(visible, np.nan_to_num(away, posinf=0) - np.nan_to_num(home, posinf=0), 0)
    p_home = 1 / (1 + np.exp(-np.clip(delta / CONFIG["distance_scale_metres"], -20, 20)))
    p_home = uniform_filter1d(p_home, size=25, mode="nearest")
    tags, tagged = tag_evidence(tracking)
    weight = CONFIG["tag_evidence_weight"] * tagged
    p_home = (1 - weight) * p_home + weight * tags[:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        speed = np.nanmedian(tracking.velocidad, axis=1)
    data = np.column_stack([np.minimum(home, 30), np.minimum(away, 30), delta,
        tracking.balon_visible, np.nan_to_num(speed), tracking.visible.sum(1),
        np.nan_to_num(tracking.balon_velocidad), tags, tagged])
    return p_home, np.nan_to_num(data, posinf=30).astype(np.float32), tagged


def viterbi(probabilities, active):
    """Offline 3-state Markov decoding with fixed transition cost (not GT fitted)."""
    output = np.full(len(probabilities), "X", dtype="<U1")
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    transition = np.full((3, 3), CONFIG["temporal_penalty"], dtype=np.float64)
    np.fill_diagonal(transition, 0)
    for start, end in zip(edges[::2], edges[1::2]):
        cost = -np.log(np.clip(probabilities[start:end], 1e-5, 1))
        previous = np.empty((end - start, 3), dtype=np.int8)
        value = cost[0]
        for i in range(1, len(cost)):
            candidates = value[:, None] + transition
            previous[i] = np.argmin(candidates, axis=0)
            value = candidates.min(axis=0) + cost[i]
        state = int(value.argmin())
        path = np.empty(end - start, np.int8)
        path[-1] = state
        for i in range(len(path) - 1, 0, -1):
            state = previous[i, state]
            path[i - 1] = state
        output[start:end] = np.array(["H", "A", "D"])[path]
    return output


def combine(p_home, p_dead):
    return np.column_stack([(1 - p_dead) * p_home, (1 - p_dead) * (1 - p_home), p_dead])


def pseudo_targets(times, labels, dead, tracking, tagged):
    """High-purity algorithmic targets; no match annotation is loaded here."""
    targets = np.full(len(times), -1, np.int8)
    for i, t in enumerate(times):
        a, b = max(0, round((t - 1) * 25)), min(tracking.n_frames, round((t + 1) * 25))
        if b <= a or np.any(labels[a:b] == "X"):
            continue
        if dead[a:b].mean() >= CONFIG["pseudo_class_purity"]:
            targets[i] = 1
        elif (dead[a:b].mean() == 0 and tagged[a:b].mean() > 0.75
              and tracking.balon_visible[a:b].mean() > 0.75
              and np.isin(labels[a:b], ["H", "A"]).mean() >= CONFIG["pseudo_class_purity"]):
            targets[i] = 0
    return targets


def train_dead(features, target, times, name):
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import joblib

    split = np.quantile(times, CONFIG["pseudo_train_fraction"])
    train = (times < split - CONFIG["purge_seconds"]) & (target >= 0)
    valid = (times > split + CONFIG["purge_seconds"]) & (target >= 0)
    if set(target[train]) != {0, 1}:
        raise ValueError("Both automatic pseudo classes are required to train fusion")
    components = min(CONFIG["pca_components"], features.shape[1], int(train.sum()) - 1)
    model = make_pipeline(SimpleImputer(), StandardScaler(),
        PCA(n_components=components, svd_solver="randomized", random_state=0),
        LogisticRegression(C=CONFIG["logistic_C"], class_weight="balanced", max_iter=2000, random_state=0))
    started = time.perf_counter()
    model.fit(features[train], target[train])
    quality = {"train_clips": int(train.sum()), "valid_clips": int(valid.sum()),
        "train_dead": int((target[train] == 1).sum()),
        "valid_dead": int((target[valid] == 1).sum()),
        "training_seconds": time.perf_counter() - started,
        "meaning": "Agreement with automatic pseudo labels; NOT ground truth accuracy"}
    if valid.any():
        pred = model.predict(features[valid])
        quality["pseudo_macro_f1"] = float(f1_score(target[valid], pred, average="macro"))
        quality["pseudo_balanced_accuracy"] = float(balanced_accuracy_score(target[valid], pred))
    joblib.dump(model, BASE / f"{name}.joblib")
    return model.predict_proba(features)[:, 1], quality


def write_submission(path, labels):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "label"])
        writer.writerows(enumerate(labels))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate():
    BASE.mkdir(parents=True, exist_ok=True)
    # Freeze the experiment before any official evaluation.
    freeze = dict(CONFIG)
    freeze["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    freeze["baseline_source_sha256"] = hashlib.sha256(
        (ROOT / "scripts" / "generate_submission.py").read_bytes()).hexdigest()
    (BASE / "experiment.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    started = time.perf_counter()
    tracking = load()
    labels, dead, active = baseline(tracking)
    p_home, x_track, tagged = tracking_inputs(tracking)
    # Baseline D and restart mask provide a weak prior, never a hard override in fusion.
    p_dead = np.where(labels == "D", 0.8, 0.08)
    p_dead[dead] = 0.95
    variants = {"baseline_preserved": labels,
                "tracking_states": viterbi(combine(p_home, p_dead), active)}
    feature_path = BASE / "features.npz"
    if not feature_path.exists():
        raise FileNotFoundError("Extract full features first; smoke features cannot generate fusion submissions")
    meta = json.loads(feature_path.with_suffix(".json").read_text(encoding="utf-8"))
    if not meta["complete"]:
        raise ValueError("Refusing to score a partial extraction as full multimodal")
    video_path = ROOT / "raw" / "tactical" / "BAR-ATH_tactical.mp4"
    if meta["video_bytes"] != video_path.stat().st_size:
        raise ValueError("Feature cache was extracted from a different video")
    with np.load(feature_path) as cache:
        times = cache["times"]
        if times[0] > 1.1 or times[-1] < tracking.n_frames / 25 - 3:
            raise ValueError("Multimodal cache does not cover the tactical video")
        if not np.all(np.diff(times) > 0):
            raise ValueError("Feature timestamps must be strictly increasing")
        frames = np.clip(np.rint(times * 25).astype(int), 0, tracking.n_frames - 1)
        full_times = np.arange(tracking.n_frames) / 25
        whistle = np.interp(full_times, times, cache["whistle"])
        # A whistle is soft evidence, and only reinforces an existing dead-ball cue.
        p_audio = np.clip(p_dead + CONFIG["whistle_weight"] * whistle * (p_dead > 0.2), 0.01, 0.99)
        variants["tracking_audio"] = viterbi(combine(p_home, p_audio), active)
        targets = pseudo_targets(times, labels, dead, tracking, tagged)
        qualities = {}
        np.save(BASE / "pseudo_targets.npy", targets)
        for representation in ("video", "field"):
            name = "fusion_global" if representation == "video" else "fusion_field"
            features = np.column_stack([x_track[frames], cache[representation], cache["audio"], cache["whistle"]])
            learned, quality = train_dead(features, targets, times, name)
            learned = np.interp(full_times, times, learned)
            fused_dead = (CONFIG["dead_prior_weight"] * p_audio + CONFIG["learned_dead_weight"] * learned)
            variants[name] = viterbi(combine(p_home, fused_dead), active)
            qualities[name] = quality
        np.savez_compressed(BASE / "frame_probabilities.npz", p_home=p_home,
                            p_dead_baseline=p_dead, whistle=whistle, p_dead_last_fusion=fused_dead)
    manifest = {"config": freeze, "generation_seconds": time.perf_counter() - started,
                "feature_metadata": meta, "pseudo_validation": qualities, "submissions": {},
                "python": sys.version,
                "packages": {name: importlib.metadata.version(name) for name in
                    ["numpy", "scipy", "scikit-learn", "torch", "torchvision", "transformers",
                     "imageio-ffmpeg", "reportlab"]}}
    for name, prediction in variants.items():
        if len(prediction) != tracking.n_frames or not set(prediction) <= set("HADX"):
            raise ValueError(f"Invalid predictions: {name}")
        path = BASE / "results" / f"{name}.csv"
        digest = write_submission(path, prediction)
        manifest["submissions"][name] = {"sha256": digest, "frames": len(prediction),
            "counts": {x: int((prediction == x).sum()) for x in "HADX"}}
        print(f"Generated {name}: {tracking.n_frames} rows, SHA256 {digest}", flush=True)
    (BASE / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def score(official_repo, bootstrap=1000):
    script = official_repo / "evaluation" / "run_evaluation.py"
    if not script.is_file():
        raise FileNotFoundError(script)
    cmd = [sys.executable, str(script), "--results", str(BASE / "results"),
           "--out", str(BASE / "evaluation"), "--bootstrap", str(bootstrap)]
    completed = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (BASE / "evaluation_log.txt").write_text(completed.stdout + completed.stderr, encoding="utf-8")
    print(completed.stdout)
    if completed.returncode:
        raise RuntimeError(completed.stderr or "Official evaluator rejected a submission")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "score"))
    parser.add_argument("--official-repo", type=Path, default=ROOT.parent / "more-than-a-hack-2027")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if args.action == "generate":
        generate()
    else:
        score(args.official_repo, args.bootstrap)


if __name__ == "__main__":
    main()
