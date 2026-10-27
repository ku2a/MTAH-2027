"""Supervised temporal segmentation from other matches only.

Training/model/decoder selection reads external game 1 and game 2. It never
loads the challenge ground truth or any reports from the challenge evaluator.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import nn
from torch.nn import functional as F

from mtah_2027.possession_features import BASE, ROOT, STRIDE, control_features


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.conv1 = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.dropout = nn.Dropout(0.15)

    def forward(self, x):
        hidden = self.conv1(x).transpose(1, 2)
        hidden = F.gelu(self.norm1(hidden)).transpose(1, 2)
        hidden = self.dropout(hidden)
        hidden = self.conv2(hidden).transpose(1, 2)
        hidden = F.gelu(self.norm2(hidden)).transpose(1, 2)
        return x + self.dropout(hidden)


class Stage(nn.Module):
    def __init__(self, inputs, width=96):
        super().__init__()
        self.input = nn.Conv1d(inputs, width, 1)
        self.blocks = nn.Sequential(*[TemporalBlock(width, d) for d in (1, 2, 4, 8, 16)])
        self.classes = nn.Conv1d(width, 3, 1)
        self.boundary = nn.Conv1d(width, 1, 1)

    def forward(self, x):
        hidden = self.blocks(self.input(x))
        return self.classes(hidden), self.boundary(hidden).squeeze(1)


class PossessionTCN(nn.Module):
    """Two-stage offline temporal network with a boundary-detection head."""
    def __init__(self, inputs, width=96):
        super().__init__()
        self.first = Stage(inputs, width)
        self.refinement = Stage(inputs + 3, width)

    def forward(self, x):
        initial, _ = self.first(x)
        refined, boundaries = self.refinement(torch.cat([x, initial.softmax(1)], 1))
        return initial, refined, boundaries


def load_game(number):
    with np.load(BASE / f"game{number}_features.npz") as cache:
        return {k: cache[k] for k in cache.files}


def decode(probability, periods, penalty, boundary=None):
    """Viterbi at 5 Hz; optional learned boundary lowers transition costs."""
    result = np.full(len(probability), 3, np.int8)
    edges = np.flatnonzero(np.diff(np.r_[-1, periods, -1]))
    transition = np.ones((3, 3)) - np.eye(3)
    for start, end in zip(edges[:-1], edges[1:]):
        if periods[start] == 0:
            continue
        costs = -np.log(np.clip(probability[start:end], 1e-6, 1))
        back = np.empty((len(costs), 3), np.int8)
        value = costs[0]
        for i in range(1, len(costs)):
            factor = 1 if boundary is None else 1 - 0.8 * float(boundary[start + i])
            candidates = value[:, None] + penalty * factor * transition
            back[i] = candidates.argmin(0)
            value = candidates.min(0) + costs[i]
        state = int(value.argmin())
        path = np.empty(len(costs), np.int8)
        path[-1] = state
        for i in range(len(costs) - 1, 0, -1):
            state = int(back[i, state])
            path[i - 1] = state
        result[start:end] = path
    return result


def official_metrics():
    folder = ROOT.parent / "more-than-a-hack-2027" / "evaluation"
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    import possession_metrics
    return possession_metrics


def evaluate_external(game, probabilities, penalty, boundaries=None):
    pm = official_metrics()
    scores = []
    for view, p in enumerate(probabilities):
        boundary = None if boundaries is None else boundaries[view]
        predicted = decode(p, game["periods"], penalty, boundary)
        full = np.repeat(predicted, STRIDE)[:len(game["full_labels"])]
        score = pm.evaluate(game["full_labels"], full)
        scores.append({k: float(score[k]) for k in ("spell_f1_mean", "macro_f1", "accuracy")})
    return {"views": scores, "spell_f1_mean": float(np.mean([s["spell_f1_mean"] for s in scores])),
            "macro_f1": float(np.mean([s["macro_f1"] for s in scores]))}


def choose_decoder(game, probabilities, boundaries=None):
    trials = []
    for penalty in (0.5, 1.5, 3.0, 5.0):
        for use_boundary in ((False, True) if boundaries is not None else (False,)):
            result = evaluate_external(game, probabilities, penalty, boundaries if use_boundary else None)
            trials.append({"penalty": penalty, "use_boundary": use_boundary, **result})
    return max(trials, key=lambda r: (r["spell_f1_mean"], r["macro_f1"])), trials


def feature_scale(games):
    values = np.concatenate([g["x"].reshape(-1, g["x"].shape[-1]) for g in games])
    # Team-pair statistics share the same scaling, preserving swap equivariance.
    swap = games[0]["swap"]
    mean = values.mean(0)
    std = values.std(0).clip(0.05)
    mean = (mean + mean[swap]) / 2
    std = (std + std[swap]) / 2
    return mean.astype(np.float32), std.astype(np.float32)


def tcn_probabilities(model, x, mean, std, device, swap):
    model.eval()
    probabilities, boundaries = [], []
    with torch.inference_mode():
        for view in x:
            # Symmetric test-time augmentation enforces fair treatment of both teams.
            outputs, edges = [], []
            for flip in (False, True):
                raw = view[:, swap] if flip else view
                value = torch.as_tensor(((raw - mean) / std).T[None], device=device)
                _, logits, boundary = model(value)
                p = logits.softmax(1)[0].T.cpu().numpy()
                if flip:
                    p = p[:, [1, 0, 2]]
                outputs.append(p)
                edges.append(boundary.sigmoid()[0].cpu().numpy())
            probabilities.append(np.mean(outputs, axis=0))
            boundaries.append(np.mean(edges, axis=0))
    return np.stack(probabilities), np.stack(boundaries)


def train_tcn(games, epochs=24, valid=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(42)
    mean, std = feature_scale(games)
    swap = games[0]["swap"]
    model = PossessionTCN(len(mean)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    counts = np.bincount(np.concatenate([g["y"][g["y"] < 3] for g in games]), minlength=3)
    weights = torch.as_tensor(np.sqrt(counts.sum() / np.maximum(counts, 1)), dtype=torch.float32, device=device)
    weights /= weights.mean()
    history, best = [], None
    started = time.perf_counter()
    normalized = [((g["x"] - mean) / std).astype(np.float32) for g in games]
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for step in range(48):
            sequences, targets = [], []
            for _ in range(12):
                game_index = int(rng.integers(len(games)))
                g = games[game_index]
                start = int(rng.integers(0, len(g["y"]) - 384))
                view = int(rng.integers(g["x"].shape[0]))
                sequence = normalized[game_index][view, start:start + 384].copy()
                target = g["y"][start:start + 384].copy()
                if rng.random() < .5:
                    sequence = sequence[:, swap]
                    target = np.where(target < 2, 1 - target, target)
                sequences.append(sequence.T)
                targets.append(target)
            x = torch.as_tensor(np.stack(sequences), device=device)
            y = torch.as_tensor(np.stack(targets), dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            first, logits, boundary = model(x)
            # Flatten time into examples to use CUDA's deterministic 1-D NLL kernel.
            flat_target = y.reshape(-1)
            loss = F.cross_entropy(logits.transpose(1, 2).reshape(-1, 3), flat_target,
                                   weight=weights, ignore_index=3)
            loss += .5 * F.cross_entropy(first.transpose(1, 2).reshape(-1, 3), flat_target,
                                        weight=weights, ignore_index=3)
            known = (y[:, 1:] < 3) & (y[:, :-1] < 3)
            truth_edge = (y[:, 1:] != y[:, :-1]).float()
            edge_loss = F.binary_cross_entropy_with_logits(boundary[:, 1:][known], truth_edge[known],
                pos_weight=torch.tensor(12., device=device))
            logp = logits.log_softmax(1)
            same = known & (y[:, 1:] == y[:, :-1])
            smoothing = (logp[:, :, 1:] - logp[:, :, :-1].detach()).square().mean(1).clamp(max=4)
            loss += .15 * edge_loss + .05 * smoothing[same].mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        entry = {"epoch": epoch, "loss": float(np.mean(losses)), "elapsed": time.perf_counter() - started}
        if valid is not None and (epoch % 2 == 0 or epoch == epochs):
            p, boundaries = tcn_probabilities(model, valid["x"], mean, std, device, swap)
            # Epoch selection uses the same fixed decoder; decoder search comes afterward.
            result = evaluate_external(valid, p, 1.5)
            entry["validation_spell_f1"] = result["spell_f1_mean"]
            if best is None or result["spell_f1_mean"] > best["score"]:
                best = {"score": result["spell_f1_mean"], "epoch": epoch,
                        "state": copy.deepcopy(model.state_dict())}
        history.append(entry)
        print(json.dumps(entry), flush=True)
    if best is not None:
        model.load_state_dict(best["state"])
    return model, mean, std, history, epochs if best is None else best["epoch"]


def tree_data(games):
    x, y = [], []
    for g in games:
        valid = g["y"] < 3
        features = g["x"][:, valid].reshape(-1, g["x"].shape[-1])
        targets = np.tile(g["y"][valid], g["x"].shape[0])
        x += [features, features[:, g["swap"]]]
        y += [targets, np.where(targets < 2, 1 - targets, targets)]
    return np.concatenate(x), np.concatenate(y)


def train_tree(games, depth=5):
    from xgboost import XGBClassifier
    x, y = tree_data(games)
    counts = np.bincount(y, minlength=3)
    weights = np.sqrt(len(y) / np.maximum(counts, 1))[y]
    model = XGBClassifier(n_estimators=450, max_depth=depth, learning_rate=.04,
        min_child_weight=30, reg_lambda=10, subsample=.85, colsample_bytree=.9,
        objective="multi:softprob", num_class=3, tree_method="hist", device="cuda" if torch.cuda.is_available() else "cpu",
        random_state=42, n_jobs=4)
    model.fit(x, y, sample_weight=weights)
    return model


def tree_probabilities(model, x, swap):
    result = []
    for view in x:
        p = model.predict_proba(view)
        flipped = model.predict_proba(view[:, swap])[:, [1, 0, 2]]
        result.append((p + flipped) / 2)
    return np.stack(result)


def occluded_phase_prior(probability, tracking):
    """Fixed, optional automatic cue only where the ball is not observed.

    A phase is not possession ground truth. Keep P(D) unchanged and apply at
    most a factor-four H/A odds adjustment from unambiguous attacking phases.
    This integration is declared before target evaluation, never tuned on it.
    """
    votes = np.zeros((tracking.n_frames, 2), np.float32)
    path = ROOT / "raw" / "tactical" / "BAR-ATH_tactical_smart_tagging.xml"
    accepted = {"BUILD UP", "PROGRESSION", "ATTACKING TRANSITION", "CREATING CHANCES"}
    for event in ET.parse(path).iter("instance"):
        if event.findtext("code", "").upper() not in accepted:
            continue
        tags = {item.findtext("group"): item.findtext("text") for item in event.findall("label")}
        if tags.get("Team") not in tracking.nombres:
            continue
        team = tracking.nombres.index(tags["Team"])
        a = max(0, round(float(event.findtext("start")) * 25))
        b = min(tracking.n_frames, round(float(event.findtext("end")) * 25))
        votes[a:b, team] += 1
    votes = votes[::STRIDE]
    total = votes.sum(1)
    evidence = np.divide(votes[:, 0] - votes[:, 1], total, out=np.zeros(len(total)), where=total > 0)
    evidence *= ~tracking.balon_visible[::STRIDE]
    odds = np.log(np.clip(probability[:, 0], 1e-6, 1) / np.clip(probability[:, 1], 1e-6, 1))
    home = 1 / (1 + np.exp(-np.clip(odds + np.log(4) * evidence, -20, 20)))
    dead = probability[:, 2]
    return np.column_stack([(1 - dead) * home, (1 - dead) * (1 - home), dead])


def train():
    BASE.mkdir(parents=True, exist_ok=True)
    one, two = load_game(1), load_game(2)
    started = time.perf_counter()
    candidates = []
    tree_predictions = {}
    for depth in (3, 5):
        model = train_tree([one], depth)
        p = tree_probabilities(model, two["x"], two["swap"])
        best, trials = choose_decoder(two, p)
        item = {"kind": "xgb", "depth": depth, "decoder": best, "trials": trials}
        candidates.append(item)
        tree_predictions[depth] = p
        print(f"External XGB depth={depth}: spellF1={best['spell_f1_mean']:.4f}", flush=True)
    tree_choice = max(candidates, key=lambda r: r["decoder"]["spell_f1_mean"])
    tcn, mean, std, history, epochs = train_tcn([one], valid=two)
    p_tcn, edges = tcn_probabilities(tcn, two["x"], mean, std, next(tcn.parameters()).device, two["swap"])
    tcn_decoder, trials = choose_decoder(two, p_tcn, edges)
    candidates.append({"kind": "tcn", "epochs": epochs, "decoder": tcn_decoder, "trials": trials})
    p_tree = tree_predictions[tree_choice["depth"]]
    ensemble_decoder, trials = choose_decoder(two, .5 * p_tcn + .5 * p_tree, edges)
    candidates.append({"kind": "ensemble", "decoder": ensemble_decoder, "trials": trials})
    chosen = max(candidates, key=lambda r: (r["decoder"]["spell_f1_mean"], r["decoder"]["macro_f1"]))
    selection = {"training_game": 1, "validation_game": 2,
        "validation_views": ["clean", "empirical_long_gaps_seed103", "empirical_long_gaps_seed203"],
        "label_source": "external event-derived possession, not challenge GT",
        "selection_metric": "mean spellF1 on 3 views of external game 2",
        "selected": chosen, "tree": tree_choice, "tcn_epochs": epochs,
        "tcn_decoder": tcn_decoder, "ensemble_decoder": ensemble_decoder,
        "candidates": candidates, "tcn_history": history,
        "tcn_parameters": sum(p.numel() for p in tcn.parameters()),
        "feature_count": one["x"].shape[-1],
        "integration": "factor-four H/A odds cue from attacking phases only on unobserved ball; P(D) unchanged",
        "no_target_gt": True, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    # Freeze selection before refitting on both external matches and before target scoring.
    (BASE / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    final_tree = train_tree([one, two], tree_choice["depth"])
    final_tree.save_model(BASE / "xgboost.json")
    final_tcn, mean, std, final_history, _ = train_tcn([one, two], epochs=epochs)
    torch.save(final_tcn.cpu().state_dict(), BASE / "tcn.pt")
    np.savez(BASE / "normalization.npz", mean=mean, std=std, swap=one["swap"])
    selection["training_seconds"] = time.perf_counter() - started
    selection["final_history"] = final_history
    (BASE / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(f"Selected on external game: {chosen['kind']} spellF1={chosen['decoder']['spell_f1_mean']:.4f}", flush=True)


def predict():
    from xgboost import XGBClassifier
    from mtah_2027.atd import load
    from mtah_2027.multimodal import baseline, baseline_module, write_submission

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    selection = json.loads((BASE / "selection.json").read_text(encoding="utf-8"))
    tracking = load()
    reference, _, active = baseline(tracking)
    published = baseline_module()
    periods = np.zeros(tracking.n_frames, int)
    starts = np.flatnonzero(np.diff(np.r_[False, active, False]))
    for i, (a, b) in enumerate(zip(starts[::2], starts[1::2]), 1):
        periods[a:b] = i
    x, _, _ = control_features(tracking.xy, tracking.balon, tracking.equipo, periods)
    x = x[::STRIDE][None]
    with np.load(BASE / "normalization.npz") as norm:
        mean, std, swap = norm["mean"], norm["std"], norm["swap"]
    tree = XGBClassifier()
    tree.load_model(BASE / "xgboost.json")
    p_tree = tree_probabilities(tree, x, swap)[0]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tcn = PossessionTCN(x.shape[-1]).to(device)
    tcn.load_state_dict(torch.load(BASE / "tcn.pt", map_location=device, weights_only=True))
    p_tcn, edge = tcn_probabilities(tcn, x, mean, std, device, swap)
    p_tcn, edge = p_tcn[0], edge[0]
    decoders = {"xgb": selection["tree"]["decoder"], "tcn": selection["tcn_decoder"],
                "ensemble": selection["ensemble_decoder"]}
    probabilities = {"xgb": p_tree, "tcn": p_tcn, "ensemble": .5 * (p_tree + p_tcn)}
    predictions = {}
    manifest = {"selection": selection["selected"], "submissions": {}}
    for kind, p in probabilities.items():
        decoder = decoders[kind]
        small = decode(p, periods[::STRIDE], decoder["penalty"], edge if decoder["use_boundary"] else None)
        full = np.repeat(small, STRIDE)[:tracking.n_frames]
        labels = np.array(list("HADX"))[full]
        # Published second-half evaluation begins before the actual kickoff.
        labels[110808:published.KICKOFFS_PUBLICADOS["2nd Half"]] = "D"
        labels[~active] = "X"
        predictions[kind] = labels
        name = f"supervised_{kind}"
        path = BASE / "results" / f"{name}.csv"
        digest = write_submission(path, labels)
        manifest["submissions"][name] = {"sha256": digest, "decoder": decoder}
    selected = selection["selected"]["kind"]
    integrated = occluded_phase_prior(probabilities[selected], tracking)
    decoder = decoders[selected]
    small = decode(integrated, periods[::STRIDE], decoder["penalty"],
                   edge if decoder["use_boundary"] else None)
    integrated_labels = np.array(list("HADX"))[np.repeat(small, STRIDE)[:tracking.n_frames]]
    integrated_labels[110808:published.KICKOFFS_PUBLICADOS["2nd Half"]] = "D"
    integrated_labels[~active] = "X"
    manifest["submissions"]["supervised_integrated"] = {
        "kind": selected, "automatic_phase_prior": True,
        "sha256": write_submission(BASE / "results" / "supervised_integrated.csv", integrated_labels)}
    manifest["submissions"]["external_selected"] = {
        "kind": selected, "sha256": write_submission(BASE / "results" / "external_selected.csv", predictions[selected])}
    manifest["submissions"]["baseline_preserved"] = {
        "sha256": write_submission(BASE / "results" / "baseline_preserved.csv", reference)}
    np.savez_compressed(BASE / "target_probabilities.npz", tree=p_tree, tcn=p_tcn, boundaries=edge)
    (BASE / "prediction_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"external_selected": selected, "csv_files": list(manifest["submissions"])}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "predict"))
    args = parser.parse_args()
    train() if args.action == "train" else predict()


if __name__ == "__main__":
    main()
