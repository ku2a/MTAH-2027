"""External-only graph fusion selection and fixed, event-bracketed video evidence.

No command in this module reads challenge ground truth. Scoring is a separate
invocation of the official evaluator after all variants have been written.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"out/structured"
VIDEO_CONFIG={"event_threshold":.5,"peak_separation_samples":12,
              "min_dead_seconds":.5,"max_dead_seconds":45.,
              "dead_probability_floor":.8,"source":"fixed before challenge evaluation"}


def team_conditional(p):
    denominator=p[:,:2].sum(1,keepdims=True)
    return np.divide(p[:,:2],denominator,out=np.full_like(p[:,:2],.5),where=denominator>1e-8)


def mix_graph(previous,graph,quality,alpha):
    """Fuse conditional team probabilities; leave the dead-ball head unchanged."""
    if alpha==0:
        return previous.copy()
    home=previous[:,0]/np.maximum(previous[:,:2].sum(1),1e-8)
    path_home=(graph[:,0]+.02)/(graph[:,:2].sum(1)+.04)
    weight=alpha*np.clip(quality,0,1)**2*(1-graph[:,2])
    mixed=(1-weight)*home+weight*path_home
    dead=previous[:,2]
    return np.column_stack([(1-dead)*mixed,(1-dead)*(1-mixed),dead]).astype(np.float32)


def video_events(sums,counts,classes):
    scores=sums/np.maximum(counts[:,None],1)
    events=[]
    for j,name in enumerate(classes):
        if j==0:
            continue
        peaks,_=find_peaks(scores[:,j],height=VIDEO_CONFIG["event_threshold"],
                           distance=VIDEO_CONFIG["peak_separation_samples"])
        events.extend((int(i*2),str(name),float(scores[i,j])) for i in peaks)
    return sorted(events)


def fuse_video(probabilities,boundaries,periods,events):
    """Only bracket stoppages by an OUT and a subsequent visible on-ball action.

    An isolated restart or whistle cannot invent a stoppage onset. No intervals
    cross a period boundary. Direct restart actions also sharpen existing D->live
    evidence locally, but do not infer the team from jersey appearance.
    """
    p=probabilities.copy()
    b=boundaries.copy()
    ends={"PASS","DRIVE","HEADER","HIGH PASS","CROSS","THROW IN","SHOT","FREE KICK"}
    intervals=[]
    for i,(frame,kind,confidence) in enumerate(events):
        if kind!="OUT":
            continue
        if intervals and frame<intervals[-1]["end"]:
            continue
        a=frame//5
        if a>=len(p) or periods[a]==0:
            continue
        for nxt in range(i+1,len(events)):
            end,action,strength=events[nxt]
            seconds=(end-frame)/25
            if seconds>VIDEO_CONFIG["max_dead_seconds"]:
                break
            if action not in ends or seconds<VIDEO_CONFIG["min_dead_seconds"]:
                continue
            stop=min(len(p),int(np.ceil(end/5)))
            if not np.all(periods[a:stop]==periods[a]):
                break
            old_dead=p[a:stop,2].copy()
            new_dead=np.maximum(old_dead,VIDEO_CONFIG["dead_probability_floor"])
            team=team_conditional(p[a:stop])
            p[a:stop,:2]=team*(1-new_dead[:,None])
            p[a:stop,2]=new_dead
            b[max(0,a-1):a+2]=np.maximum(b[max(0,a-1):a+2],.9)
            b[max(0,stop-1):min(len(b),stop+2)]=np.maximum(b[max(0,stop-1):min(len(b),stop+2)],.9)
            intervals.append({"start":frame,"end":end,"out_score":confidence,"end_score":strength,"end_action":action})
            break
    for frame,kind,_ in events:
        if kind not in {"THROW IN","FREE KICK"}:
            continue
        at=frame//5
        if at>=len(p) or periods[at]==0:
            continue
        # Two samples of clear live evidence at the restart, preserving team odds.
        stop=min(len(p),at+2)
        old=p[at:stop,2].copy()
        team=team_conditional(p[at:stop])
        dead=np.minimum(old,.1)
        p[at:stop,:2]=team*(1-dead[:,None]); p[at:stop,2]=dead
        b[at:stop]=np.maximum(b[at:stop],.9)
    np.testing.assert_allclose(p.sum(1),1,atol=1e-5)
    return p,b,intervals


def select():
    import torch
    from mtah_2027.control_models import ControlNet,load_game,probabilities
    from mtah_2027.possession_models import feature_scale,official_metrics
    from mtah_2027.duration_decode import semimarkov
    torch.set_num_threads(2)
    prior_selection=json.loads((ROOT/"out/controlnet/selection.json").read_text())
    game=load_game(3)
    cache=BASE/"control_external.npz"
    if cache.exists():
        with np.load(cache) as z:
            previous,boundaries=z["probabilities"],z["boundaries"]
    else:
        mean,std=feature_scale([load_game(1),load_game(2)])
        device="cuda" if torch.cuda.is_available() else "cpu"
        model=ControlNet(60,False).to(device)
        model.load_state_dict(torch.load(ROOT/"out/controlnet/memory_validation.pt",weights_only=True,map_location=device))
        previous,boundaries=probabilities(model,game["x"],mean,std,game["swap"],device)
        np.savez_compressed(cache,probabilities=previous,boundaries=boundaries)
    graph=[]
    quality=[]
    for name in ("clean","noise1","noise2"):
        with np.load(BASE/f"graph_external_{name}.npz") as z:
            graph.append(z["probabilities"]);quality.append(z["quality"])
    decoder={k:prior_selection["selected"]["decoder"][k] for k in ("penalty","duration_weight","use_boundary")}
    metric=official_metrics()
    candidates=[]
    for alpha in (0.,.25,.5,.75,1.):
        scores=[]
        for view in range(3):
            p=mix_graph(previous[view],graph[view],quality[view],alpha)
            labels=semimarkov(p,game["periods"],decoder["penalty"],decoder["duration_weight"],
                             prior_selection["duration_prior_validation"],boundaries[view])
            score=metric.evaluate(game["full_labels"],np.repeat(labels,5)[:len(game["full_labels"])])
            scores.append(float(score["spell_f1_mean"]))
        result={"graph_weight":alpha,"external_spell_f1":float(np.mean(scores)),"views":scores}
        candidates.append(result)
        print(json.dumps(result),flush=True)
    best=max(candidates,key=lambda c:(c["external_spell_f1"],-c["graph_weight"]))
    manifest={"selected":best,"candidates":candidates,"validation":"Metrica game3, clean + two corrupted views",
              "base_model_training_games":[1,2],"path_model_training":"Sportec, published checkpoint140",
              "decoder":decoder,"video_config":VIDEO_CONFIG,"no_target_ground_truth":True,
              "video_fusion_selected_on_external_data":False,
              "video_fusion_status":"fixed exploratory ablation; external annotated video unavailable"}
    (BASE/"selection.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


def predict():
    from mtah_2027.atd import load
    from mtah_2027.possession_graph import target_periods
    from mtah_2027.multimodal import write_submission,baseline_module
    from mtah_2027.duration_decode import semimarkov
    import pandas as pd
    tr=load()
    periods=target_periods(tr)[::5]
    selection=json.loads((BASE/"selection.json").read_text())
    previous_selection=json.loads((ROOT/"out/controlnet/selection.json").read_text())
    with np.load(ROOT/"out/controlnet/probabilities.npz") as z:
        previous,boundaries=z["selected"],z["boundaries"]
    with np.load(BASE/"graph_target.npz") as z:
        graph,quality=z["probabilities"],z["quality"]
    with np.load(BASE/"video.npz") as z:
        if not bool(z["complete"]):
            raise RuntimeError("T-DEED extraction must complete before generating full-match outputs")
        sums,counts,classes=z["sums"],z["counts"],z["classes"]
    with np.load(BASE/"video_focused.npz") as z:
        if not bool(z["complete"]):
            raise RuntimeError("Native-resolution verification must complete before fusion")
        use=z["counts"]>0
        sums[use]=z["sums"][use]; counts[use]=z["counts"][use]
    events=video_events(sums,counts,classes)
    selected=mix_graph(previous,graph,quality,selection["selected"]["graph_weight"])
    graph_only=mix_graph(previous,graph,quality,1.)
    fused,new_boundaries,intervals=fuse_video(selected,boundaries,periods,events)
    alternatives={"graph_only":(graph_only,boundaries),"graph_selected":(selected,boundaries),
                  "graph_video":(fused,new_boundaries)}
    config=selection["decoder"]
    hashes={}
    for name,(p,b) in alternatives.items():
        labels=semimarkov(p,periods,config["penalty"],config["duration_weight"],
                         previous_selection["duration_prior_final"],b)
        full=np.array(list("HADX"))[np.repeat(labels,5)[:tr.n_frames]]
        baseline=baseline_module()
        full[baseline.BLOQUES_EVALUADOS[1][0]:baseline.KICKOFFS_PUBLICADOS["2nd Half"]]="D"
        full[~baseline.mascara_evaluada(tr.n_frames)]="X"
        hashes[name]=write_submission(BASE/"results"/f"{name}.csv",full)
    old=pd.read_csv(ROOT/"out/controlnet/results/control_selected.csv")["label"].to_numpy()
    hashes["previous_control"]=write_submission(BASE/"results/previous_control.csv",old)
    manifest={"hashes":hashes,"selected_graph_weight":selection["selected"]["graph_weight"],
              "video_events":len(events),"video_event_counts":{name:sum(e[1]==name for e in events) for name in sorted({e[1] for e in events})},
              "video_bracketed_stoppages":len(intervals),"video_config":VIDEO_CONFIG}
    (BASE/"video_intervals.json").write_text(json.dumps(intervals,indent=2),encoding="utf-8")
    (BASE/"prediction_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    np.savez_compressed(BASE/"fused_probabilities.npz",probabilities=fused,boundaries=new_boundaries)
    print(json.dumps(manifest,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["select","predict"])
    args=parser.parse_args()
    select() if args.action=="select" else predict()
