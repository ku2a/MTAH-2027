"""Hierarchical recurrent/attention control network + external duration learning.

All model and decoder selection uses external game 3. Target labels and target
evaluation reports are never loaded by training. Old models remain unchanged.
"""
import argparse
import copy
import hashlib
import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mtah_2027.control_data import BASE, OLD_BASE, ROOT, STRIDE, advanced_features
from mtah_2027.duration_decode import duration_prior, semimarkov
from mtah_2027.possession_models import (PossessionTCN, TemporalBlock, decode, feature_scale,
    official_metrics, tcn_probabilities)


class ControlNet(nn.Module):
    def __init__(self, inputs=60, attention=False, width=96):
        super().__init__()
        self.projection = nn.Conv1d(inputs, width, 1)
        self.local = nn.Sequential(*[TemporalBlock(width, d) for d in (1, 2, 4)])
        self.memory = nn.GRU(width, width, 2, batch_first=True, bidirectional=True, dropout=.15)
        self.reduce = nn.Linear(2*width, width)
        self.attention_enabled = attention
        if attention:
            self.norm = nn.LayerNorm(width)
            self.qkv = nn.Linear(width, 3*width)
            self.attn_out = nn.Linear(width, width)
            self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width), nn.GELU(),
                                    nn.Dropout(.1), nn.Linear(2*width, width))
        self.dead = nn.Linear(width, 1)
        self.team = nn.Linear(width, 2)
        self.edges = nn.Linear(width, 2)

    def forward(self, x):
        hidden = self.local(self.projection(x)).transpose(1, 2)
        hidden, _ = self.memory(hidden)
        hidden = F.gelu(self.reduce(hidden))
        if self.attention_enabled:
            batch, length, width = hidden.shape
            qkv = self.qkv(self.norm(hidden)).reshape(batch, length, 3, 4, width//4)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                attended = F.scaled_dot_product_attention(q, k, v,
                    dropout_p=.1 if self.training else 0)
            attended = attended.transpose(1, 2).reshape(batch, length, width)
            hidden = hidden + self.attn_out(attended)
            hidden = hidden + self.ff(hidden)
        return self.dead(hidden).squeeze(-1), self.team(hidden), self.edges(hidden)


def deterministic():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_game(number):
    with np.load(BASE/f"game{number}.npz") as cache:
        return {key: cache[key] for key in cache.files}


def probabilities(model, views, mean, std, swap, device):
    """Overlapping 102-s windows, symmetric H/A inference, weighted averaging."""
    model.eval()
    all_p, all_b = [], []
    with torch.inference_mode():
        for view in views:
            outputs, boundaries = [], []
            for flip in (False, True):
                raw = view[:, swap] if flip else view
                raw = ((raw-mean)/std).astype(np.float32)
                n = len(raw)
                total = np.zeros((n, 3), np.float64)
                total_b = np.zeros(n, np.float64)
                weights = np.zeros(n, np.float64)
                starts = list(range(0, max(1, n-511), 256))
                if starts[-1] != max(0, n-512):
                    starts.append(max(0, n-512))
                for first in range(0, len(starts), 8):
                    positions = starts[first:first+8]
                    clips = [raw[a:a+512] for a in positions]
                    length = max(len(c) for c in clips)
                    batch = np.stack([np.pad(c, ((0, length-len(c)), (0,0)), mode="edge") for c in clips])
                    x = torch.as_tensor(batch.transpose(0,2,1), device=device)
                    dead, team, edge = model(x)
                    d = dead.sigmoid()
                    p = torch.cat([(1-d[..., None])*team.softmax(-1), d[...,None]], -1).cpu().numpy()
                    b = edge.sigmoid().max(-1).values.cpu().numpy()
                    for j, a in enumerate(positions):
                        count = min(length, n-a)
                        weight = np.maximum(.1, np.hanning(count))
                        total[a:a+count] += p[j,:count]*weight[:,None]
                        total_b[a:a+count] += b[j,:count]*weight
                        weights[a:a+count] += weight
                p = total / weights[:,None]
                if flip:
                    p = p[:,[1,0,2]]
                outputs.append(p)
                boundaries.append(total_b/weights)
            all_p.append(np.mean(outputs, axis=0))
            all_b.append(np.mean(boundaries, axis=0))
    return np.stack(all_p), np.stack(all_b)


def evaluate(game, p, boundaries, decoder, prior):
    pm = official_metrics()
    scores = []
    for i, view in enumerate(p):
        small = semimarkov(view, game["periods"], decoder["penalty"], decoder["duration_weight"], prior,
                           boundaries[i] if decoder["use_boundary"] else None)
        score = pm.evaluate(game["full_labels"], np.repeat(small, STRIDE)[:len(game["full_labels"])])
        scores.append({k: float(score[k]) for k in ("spell_f1_mean", "macro_f1", "accuracy")})
    return {"views": scores, "spell_f1_mean": float(np.mean([s["spell_f1_mean"] for s in scores])),
            "macro_f1": float(np.mean([s["macro_f1"] for s in scores]))}


def select_decoder(game, p, boundaries, prior):
    trials = []
    for penalty in (1.5, 3., 5.):
        for duration_weight in (0., .3, .8):
            decoder = {"penalty": penalty, "duration_weight": duration_weight, "use_boundary": True}
            result = evaluate(game, p, boundaries, decoder, prior)
            trials.append({**decoder, **result})
            print(f"External decoder penalty={penalty} duration={duration_weight}: "
                  f"spellF1={result['spell_f1_mean']:.4f}",flush=True)
    return max(trials, key=lambda r:(r["spell_f1_mean"], r["macro_f1"])), trials


def segment_weights(y):
    edges = np.flatnonzero(np.r_[True, y[1:] != y[:-1], True])
    weights = np.ones(len(y), np.float32)
    for a,b in zip(edges[:-1], edges[1:]):
        weights[a:b] = np.clip(np.sqrt(50/max(1,b-a)), .35, 3)
    return weights


def fit(games, attention, epochs=30, valid=None, seed=74):
    deterministic()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mean, std = feature_scale(games)
    swap = games[0]["swap"]
    model = ControlNet(len(mean), attention).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0006, weight_decay=.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    normalized = [((g["x"]-mean)/std).astype(np.float32) for g in games]
    weights = [segment_weights(g["y"]) for g in games]
    history, best, start_time = [], None, time.perf_counter()
    for epoch in range(1, epochs+1):
        model.train()
        losses = []
        for _ in range(48):
            inputs, labels, importance = [], [], []
            for _ in range(10):
                k = int(rng.integers(len(games)))
                game = games[k]
                a = int(rng.integers(len(game["y"])-512))
                view = int(rng.integers(game["x"].shape[0]))
                x, y = normalized[k][view,a:a+512].copy(), game["y"][a:a+512].copy()
                if rng.random() < .5:
                    x = x[:,swap]
                    y = np.where(y<2,1-y,y)
                inputs.append(x.T)
                labels.append(y)
                importance.append(weights[k][a:a+512])
            x = torch.as_tensor(np.stack(inputs), device=device)
            y = torch.as_tensor(np.stack(labels), dtype=torch.long, device=device)
            weight = torch.as_tensor(np.stack(importance), device=device)
            known, alive = y<3, y<2
            optimizer.zero_grad(set_to_none=True)
            dead, team, boundary = model(x)
            dead_truth = (y==2).float()
            dead_loss = F.binary_cross_entropy_with_logits(dead, dead_truth, reduction="none")
            team_loss = F.cross_entropy(team.reshape(-1,2), y.clamp(max=1).reshape(-1), reduction="none").reshape_as(y)
            loss = (dead_loss[known]*weight[known]).mean() + (team_loss[alive]*weight[alive]).mean()
            d = dead.sigmoid()[known]
            truth = dead_truth[known]
            dice = 1-(2*(d*truth).sum()+1)/(d.sum()+truth.sum()+1)
            transition_mask = known[:,1:] & known[:,:-1]
            transition = torch.stack([(dead_truth[:,1:] != dead_truth[:,:-1]).float(),
                                      ((y[:,1:] != y[:,:-1]) & alive[:,1:] & alive[:,:-1]).float()], -1)
            edge_loss = F.binary_cross_entropy_with_logits(boundary[:,1:][transition_mask],
                transition[transition_mask], pos_weight=torch.tensor([10.,15.],device=device))
            loss += .3*dice + .15*edge_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()
            losses.append(float(loss.detach()))
        schedule.step()
        entry = {"epoch":epoch,"loss":float(np.mean(losses)),"seconds":time.perf_counter()-start_time}
        if valid is not None and epoch%3 == 0:
            p,b = probabilities(model, valid["x"], mean,std,swap,device)
            score = evaluate(valid,p,b,{"penalty":3.,"duration_weight":0.,"use_boundary":True},None)
            entry["external_spell_f1"] = score["spell_f1_mean"]
            if best is None or score["spell_f1_mean"] > best["score"]:
                best={"score":score["spell_f1_mean"],"epoch":epoch,"state":copy.deepcopy(model.state_dict())}
        history.append(entry)
        print(json.dumps(entry),flush=True)
    if best is not None:
        model.load_state_dict(best["state"])
    return model,mean,std,history,epochs if best is None else best["epoch"]


def legacy_probabilities(game):
    device="cuda" if torch.cuda.is_available() else "cpu"
    with np.load(OLD_BASE/"normalization.npz") as cache:
        mean,std,swap=cache["mean"],cache["std"],cache["swap"]
    model=PossessionTCN(len(mean)).to(device)
    model.load_state_dict(torch.load(OLD_BASE/"tcn.pt",map_location=device,weights_only=True))
    return tcn_probabilities(model,game["core"],mean,std,device,swap)


def combine_heads(old,new,mode):
    if mode=="average":
        return .5*(old+new)
    dead = new[...,2] if mode=="new_dead" else old[...,2]
    team = old if mode=="new_dead" else new
    home=team[...,0]/np.maximum(team[...,0]+team[...,1],1e-9)
    return np.stack([(1-dead)*home,(1-dead)*(1-home),dead],-1)


def refine_selection():
    """Test complementary heads on external game 3 before target scoring."""
    deterministic()
    selection=json.loads((BASE/"selection.json").read_text(encoding="utf-8"))
    started=time.perf_counter()
    training=[load_game(i) for i in (1,2)]
    valid=load_game(3)
    mean,std=feature_scale(training)
    base=max((c for c in selection["candidates"] if c["kind"] in ("memory","attention")),
             key=lambda c:c["decoder"]["spell_f1_mean"])
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=ControlNet(60,base["attention"]).to(device)
    model.load_state_dict(torch.load(BASE/f"{base['kind']}_validation.pt",map_location=device,weights_only=True))
    new_p,new_b=probabilities(model,valid["x"],mean,std,valid["swap"],device)
    old_p,old_b=legacy_probabilities(valid)
    priors=selection["duration_prior_validation"]
    hybrid=[]
    for mode in ("average","new_dead","new_team"):
        p=combine_heads(old_p,new_p,mode)
        decoder,trials=select_decoder(valid,p,.5*(old_b+new_b),priors)
        hybrid.append({"kind":"hybrid","mode":mode,"neural_kind":base["kind"],
                       "attention":base["attention"],"epochs":base["epochs"],"decoder":decoder,"trials":trials,
                       "parameters":base["parameters"]})
        print(f"Hybrid {mode}: {decoder['spell_f1_mean']:.4f}",flush=True)
    original=selection.get("initial_selected",selection["selected"])
    chosen=max(selection["candidates"]+hybrid,
               key=lambda c:(c["decoder"]["spell_f1_mean"],c["decoder"]["macro_f1"]))
    old_neural=selection["selected"].get("neural_kind",selection["selected"]["kind"])
    new_neural=chosen.get("neural_kind",chosen["kind"])
    if new_neural != old_neural and new_neural!="legacy_duration":
        final,mean,std,history,_=fit(training+[valid],chosen["attention"],epochs=chosen["epochs"])
        torch.save(final.cpu().state_dict(),BASE/"selected.pt")
        np.savez(BASE/"normalization.npz",mean=mean,std=std,swap=valid["swap"])
        selection["final_history"]=history
    selection["initial_selected"]=original
    selection["selected"]=chosen
    selection["hybrid_candidates"]=hybrid
    selection["hybrid_seconds"]=time.perf_counter()-started
    selection["source_sha256"]=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest()
    (BASE/"selection.json").write_text(json.dumps(selection,indent=2),encoding="utf-8")
    print(f"External final selection: {chosen['kind']} {chosen.get('mode','')} "
          f"({chosen['decoder']['spell_f1_mean']:.4f})",flush=True)


def train():
    deterministic()
    BASE.mkdir(parents=True,exist_ok=True)
    games=[load_game(i) for i in (1,2,3)]
    training,valid=games[:2],games[2]
    prior=duration_prior(training)
    candidates=[]
    started=time.perf_counter()
    p,b=legacy_probabilities(valid)
    legacy_decoder, trials=select_decoder(valid,p,b,prior)
    candidates.append({"kind":"legacy_duration","decoder":legacy_decoder,"trials":trials})
    print(f"Legacy duration external: {legacy_decoder['spell_f1_mean']:.4f}",flush=True)
    for kind,attention in (("memory",False),("attention",True)):
        model,mean,std,history,epochs=fit(training,attention,valid=valid)
        p,b=probabilities(model,valid["x"],mean,std,valid["swap"],next(model.parameters()).device)
        decoder,trials=select_decoder(valid,p,b,prior)
        candidates.append({"kind":kind,"attention":attention,"epochs":epochs,"decoder":decoder,
                           "history":history,"trials":trials,"parameters":sum(p.numel() for p in model.parameters())})
        torch.save(model.cpu().state_dict(),BASE/f"{kind}_validation.pt")
        print(f"Candidate {kind}: {decoder['spell_f1_mean']:.4f}",flush=True)
    chosen=max(candidates,key=lambda c:(c["decoder"]["spell_f1_mean"],c["decoder"]["macro_f1"]))
    selection={"training_games":[1,2],"validation_game":3,"selected":chosen,"candidates":candidates,
               "duration_prior_validation":prior,"features":60,"no_target_gt":True,
               "source_sha256":hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest()}
    (BASE/"selection.json").write_text(json.dumps(selection,indent=2),encoding="utf-8")
    if chosen["kind"] != "legacy_duration":
        final,mean,std,history,_=fit(games,chosen["attention"],epochs=chosen["epochs"])
        torch.save(final.cpu().state_dict(),BASE/"selected.pt")
        np.savez(BASE/"normalization.npz",mean=mean,std=std,swap=games[0]["swap"])
        selection["final_history"]=history
    selection["duration_prior_final"]=duration_prior(games)
    selection["seconds"]=time.perf_counter()-started
    (BASE/"selection.json").write_text(json.dumps(selection,indent=2),encoding="utf-8")
    print(f"Selected external model: {chosen['kind']} ({chosen['decoder']['spell_f1_mean']:.4f})",flush=True)


def predict():
    from mtah_2027.atd import load
    from mtah_2027.multimodal import baseline,baseline_module,write_submission
    deterministic()
    selection=json.loads((BASE/"selection.json").read_text(encoding="utf-8"))
    tracking=load()
    reference,_,active=baseline(tracking)
    periods=np.zeros(tracking.n_frames,int)
    edges=np.flatnonzero(np.diff(np.r_[False,active,False]))
    for i,(a,b) in enumerate(zip(edges[::2],edges[1::2]),1):
        periods[a:b]=i
    features,swap,core=advanced_features(tracking.xy,tracking.balon,tracking.equipo,periods)
    selected=selection["selected"]
    legacy_p,legacy_b=legacy_probabilities({"core":core[None,::STRIDE]})
    if selected["kind"] == "legacy_duration":
        p,b=legacy_p,legacy_b
    else:
        device="cuda" if torch.cuda.is_available() else "cpu"
        with np.load(BASE/"normalization.npz") as cache:
            mean,std=cache["mean"],cache["std"]
        model=ControlNet(60,selected["attention"]).to(device)
        model.load_state_dict(torch.load(BASE/"selected.pt",map_location=device,weights_only=True))
        p,b=probabilities(model,features[None,::STRIDE],mean,std,swap,device)
        if selected["kind"]=="hybrid":
            p=combine_heads(legacy_p,p,selected["mode"])
            b=.5*(legacy_b+b)
    config=selected["decoder"]
    small=semimarkov(p[0],periods[::STRIDE],config["penalty"],config["duration_weight"],
                     selection["duration_prior_final"],b[0] if config["use_boundary"] else None)
    labels=np.array(list("HADX"))[np.repeat(small,STRIDE)[:tracking.n_frames]]
    labels[110808:baseline_module().KICKOFFS_PUBLICADOS["2nd Half"]]="D"
    labels[~active]="X"
    output=BASE/"results"
    manifest={"selected_kind":selected["kind"],"decoder":config,"hashes":{}}
    manifest["hashes"]["control_selected"]=write_submission(output/"control_selected.csv",labels)
    previous=ROOT/"out"/"supervised"/"results"/"external_selected.csv"
    import pandas as pd
    old_labels=pd.read_csv(previous)["label"].to_numpy()
    manifest["hashes"]["previous_tcn"]=write_submission(output/"previous_tcn.csv",old_labels)
    manifest["hashes"]["baseline_preserved"]=write_submission(output/"baseline_preserved.csv",reference)
    np.savez_compressed(BASE/"probabilities.npz",selected=p[0],boundaries=b[0])
    (BASE/"prediction_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("train","refine","predict"))
    args=parser.parse_args()
    if args.action=="train":
        train()
    elif args.action=="refine":
        refine_selection()
    else:
        predict()


if __name__ == "__main__":
    main()
