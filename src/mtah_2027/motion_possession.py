"""Robust motion estimation and externally selected possession segmentation.

The challenge labels and evaluation reports are never loaded here. Independent
position jitter is retained in augmentation, but no longer converted into large
one-frame apparent running speeds. Original models and output files are untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"out/motion"
PITCH=np.array([105.3,68.],np.float32)


def velocity(positions,periods,half_window=5,max_speed=12.):
    """Central displacement over 0.4 s, with period, visibility and jump guards."""
    n=len(positions)
    t=np.arange(n);before=np.maximum(0,t-half_window);after=np.minimum(n-1,t+half_window)
    dt=(after-before)/25
    dims=(n,)+(1,)*(positions.ndim-1)
    vector=(positions[after]-positions[before])*PITCH/np.maximum(dt,1/25).reshape(dims)
    valid=np.isfinite(positions).all(-1)&np.isfinite(vector).all(-1)
    in_period=(periods>0)&(periods[before]==periods)&(periods[after]==periods)
    valid &= in_period.reshape((n,)+(1,)*(valid.ndim-1))
    speed=np.linalg.norm(vector,axis=-1)
    valid &= speed<=max_speed
    return np.where(valid,speed,np.nan).astype(np.float32)


def features(xy,ball,teams,periods):
    from mtah_2027.control_data import advanced_features
    base,swap,_=advanced_features(xy,ball,teams,periods)
    movement=velocity(xy,periods)
    ball_motion=velocity(ball,periods,2,55.)
    distance=np.linalg.norm((xy-ball[:,None])*PITCH,axis=-1)
    distance=np.where(np.isfinite(distance),distance,np.inf)
    extras=[]
    for team in (0,1):
        mask=teams==team
        speeds=movement[:,mask]
        available=np.isfinite(speeds)
        count=np.maximum(available.sum(1),1)
        nearest=distance[:,mask].argmin(1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            median=np.nanmedian(speeds,axis=1)
            high=np.nanquantile(speeds,.75,axis=1)
        base[:,team*14+5]=np.nan_to_num(speeds[np.arange(len(ball)),nearest])/12
        base[:,team*14+6]=np.nan_to_num(median)/12
        extras.append(np.column_stack([
            (speeds<.75).sum(1)/count,(speeds<2).sum(1)/count,
            np.nan_to_num(high)/12,available.sum(1)/11,
            uniform_filter1d(np.nan_to_num(median),51,mode="nearest")/12]))
    # Stable column indices belong to the documented 51 core + 9 offline features.
    base[:,46]=np.clip(np.nan_to_num(ball_motion),0,45)/45
    good=np.isfinite(ball_motion)
    numerator=uniform_filter1d((good&(ball_motion<.75)).astype(float),25,mode="nearest")
    denominator=uniform_filter1d(good.astype(float),25,mode="nearest")
    base[:,59]=numerator/np.maximum(denominator,.04)
    result=np.column_stack([base,*extras]).astype(np.float32)
    swap=np.r_[swap,np.arange(65,70),np.arange(60,65)]
    assert result.shape[1]==70 and np.isfinite(result).all()
    return result,swap


def prepare():
    from mtah_2027.control_data import load_third
    from mtah_2027.possession_features import load_external,observation_noise
    from mtah_2027.atd import load
    from mtah_2027.possession_graph import target_periods
    BASE.mkdir(parents=True,exist_ok=True)
    with np.load(ROOT/"out/supervised/gap_profile.npz") as z:
        gap=z["missing"]
    audit={"speed_quantiles_median_p90_p99":{},"features":70,
           "velocity_span_seconds":.4,"no_target_labels":True}
    for number in (1,2,3):
        xy,ball,teams,periods,labels=load_third() if number==3 else load_external(number)
        views=[]
        for view in range(3):
            x,b=(xy,ball) if view==0 else observation_noise(xy,ball,100*view+1+number,gap)
            f,swap=features(x,b,teams,periods)
            views.append(f[::5])
            v=velocity(x,periods)
            audit["speed_quantiles_median_p90_p99"][f"game{number}_view{view}"]=np.nanquantile(v,[.5,.9,.99]).tolist()
        np.savez_compressed(BASE/f"game{number}.npz",x=np.stack(views),swap=swap,y=labels[::5],
                            full_labels=labels,periods=periods[::5])
        print(f"Prepared robust motion game {number}",flush=True)
    tr=load();periods=target_periods(tr)
    f,swap=features(tr.xy,tr.balon,tr.equipo,periods)
    np.savez_compressed(BASE/"target.npz",x=f[None,::5],swap=swap,periods=periods[::5])
    audit["speed_quantiles_median_p90_p99"]["target"]=np.nanquantile(velocity(tr.xy,periods),[.5,.9,.99]).tolist()
    (BASE/"data_manifest.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(json.dumps(audit,indent=2),flush=True)


def load_game(number,width=70):
    with np.load(BASE/f"game{number}.npz") as z:
        data={k:z[k] for k in z.files}
    data["x"]=data["x"][...,:width]
    data["swap"]=data["swap"][:width]
    return data


def calibrated(p,graph,quality,alpha,dead_bias):
    from mtah_2027.structured_possession import mix_graph
    p=mix_graph(p,graph,quality,alpha)
    p[:,2]*=np.exp(dead_bias)
    p/=p.sum(1,keepdims=True)
    return p


def choose_fusion(game,prob,boundary,prior,decoder):
    from mtah_2027.duration_decode import semimarkov
    from mtah_2027.possession_models import official_metrics
    graphs=[]
    for name in ("clean","noise1","noise2"):
        with np.load(ROOT/f"out/structured/graph_external_{name}.npz") as z:
            graphs.append((z["probabilities"],z["quality"]))
    metric=official_metrics()
    trials=[]
    for alpha in (0.,.25,.5,1.):
        for bias in (-.5,0.,.5):
            scores=[]
            for view,(graph,quality) in enumerate(graphs):
                p=calibrated(prob[view],graph,quality,alpha,bias)
                small=semimarkov(p,game["periods"],decoder["penalty"],decoder["duration_weight"],prior,boundary[view])
                score=metric.evaluate(game["full_labels"],np.repeat(small,5)[:len(game["full_labels"])])
                scores.append(float(score["spell_f1_mean"]))
            trial={"graph_weight":alpha,"dead_logit_bias":bias,"views":scores,"spell_f1_mean":float(np.mean(scores))}
            trials.append(trial)
            print("External fusion "+json.dumps(trial),flush=True)
    chosen=max(trials,key=lambda x:(x["spell_f1_mean"],-abs(x["dead_logit_bias"]),-x["graph_weight"]))
    return chosen,trials


def train():
    import torch
    from mtah_2027.control_models import fit,probabilities,select_decoder
    from mtah_2027.duration_decode import duration_prior
    started=time.perf_counter()
    candidates=[]
    for width in (60,70):
        games=[load_game(i,width) for i in (1,2,3)]
        model,mean,std,history,epochs=fit(games[:2],False,valid=games[2],seed=74)
        p,b=probabilities(model,games[2]["x"],mean,std,games[2]["swap"],next(model.parameters()).device)
        prior=duration_prior(games[:2])
        decoder,trials=select_decoder(games[2],p,b,prior)
        fusion,search=choose_fusion(games[2],p,b,prior,decoder)
        candidate={"width":width,"epochs":epochs,"history":history,"decoder":decoder,
                   "decoder_trials":trials,"fusion":fusion,"fusion_trials":search}
        candidates.append(candidate)
        torch.save(model.cpu().state_dict(),BASE/f"validation_{width}.pt")
        np.savez_compressed(BASE/f"validation_{width}.npz",probabilities=p,boundaries=b,mean=mean,std=std)
    chosen=max(candidates,key=lambda c:c["fusion"]["spell_f1_mean"])
    selection={"selected":chosen,"candidates":candidates,"training_games":[1,2],"validation_game":3,
               "no_target_labels":True,"previous_external_spell_f1":.661063249750485,
               "improves_external_reference":chosen["fusion"]["spell_f1_mean"]>.661063249750485,
               "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (BASE/"selection.json").write_text(json.dumps(selection,indent=2),encoding="utf-8")
    width=chosen["width"]
    games=[load_game(i,width) for i in (1,2,3)]
    model,mean,std,history,_=fit(games,False,epochs=chosen["epochs"],seed=74)
    torch.save(model.cpu().state_dict(),BASE/"selected.pt")
    np.savez(BASE/"normalization.npz",mean=mean,std=std)
    selection.update(final_history=history,duration_prior=duration_prior(games),seconds=time.perf_counter()-started)
    (BASE/"selection.json").write_text(json.dumps(selection,indent=2),encoding="utf-8")
    print(f"Selected robust motion width={width}, external spellF1={chosen['fusion']['spell_f1_mean']:.4f}",flush=True)


def predict():
    import torch
    import pandas as pd
    from mtah_2027.control_models import ControlNet,probabilities,deterministic
    from mtah_2027.duration_decode import semimarkov
    from mtah_2027.multimodal import baseline_module,write_submission
    deterministic()
    config=json.loads((BASE/"selection.json").read_text())
    choice=config["selected"];width=choice["width"]
    with np.load(BASE/"target.npz") as z:
        x,swap,periods=z["x"][...,:width],z["swap"][:width],z["periods"]
    with np.load(BASE/"normalization.npz") as z:
        mean,std=z["mean"],z["std"]
    with np.load(ROOT/"out/structured/graph_target.npz") as z:
        graph,quality=z["probabilities"],z["quality"]
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=ControlNet(width,False).to(device)
    model.load_state_dict(torch.load(BASE/"selected.pt",weights_only=True,map_location=device))
    prob,b=probabilities(model,x,mean,std,swap,device)
    p,b=prob[0],b[0]
    fusion=choice["fusion"];decoder=choice["decoder"]
    variants={"motion_selected":(fusion["graph_weight"],fusion["dead_logit_bias"]),
              "motion_without_graph":(0.,fusion["dead_logit_bias"]),
              "motion_graph_max":(1.,fusion["dead_logit_bias"])}
    hashes={}
    reference=pd.read_csv(ROOT/"out/structured/results/graph_selected.csv")
    n=len(reference)
    for name,(alpha,bias) in variants.items():
        probability=calibrated(p,graph,quality,alpha,bias)
        small=semimarkov(probability,periods,decoder["penalty"],decoder["duration_weight"],config["duration_prior"],b)
        labels=np.array(list("HADX"))[np.repeat(small,5)[:n]]
        baseline=baseline_module()
        labels[baseline.BLOQUES_EVALUADOS[1][0]:baseline.KICKOFFS_PUBLICADOS["2nd Half"]]="D"
        labels[~baseline.mascara_evaluada(n)]="X"
        hashes[name]=write_submission(BASE/"results"/f"{name}.csv",labels)
    hashes["previous_selected"]=write_submission(BASE/"results/previous_selected.csv",reference.label.to_numpy())
    previous=pd.read_csv(ROOT/"out/structured/results/graph_only.csv").label.to_numpy()
    hashes["previous_graph_max"]=write_submission(BASE/"results/previous_graph_max.csv",previous)
    np.savez_compressed(BASE/"probabilities.npz",probabilities=p,boundaries=b)
    manifest={"hashes":hashes,"selected_width":width,"fusion":fusion,"rows":n}
    (BASE/"prediction_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2),flush=True)


def finish_windows_cuda_training():
    """Avoid a reproduced cuDNN interpreter-teardown crash after successful training.

    Scoped to the tested Windows/Python 3.14/PyTorch 2.11 combination. Invoke only
    at the end of the CLI, after checkpoints and assertions finish successfully.
    Exceptions during training, saving or CUDA synchronization still propagate.
    This does not catch or suppress exceptions raised during the computation.
    """
    import ctypes
    import sys
    import torch
    if (sys.platform=="win32" and sys.version_info[:2]==(3,14)
            and torch.__version__.split("+")[0]=="2.11.0" and torch.cuda.is_available()):
        torch.cuda.synchronize()
        print("Training completed successfully; applying documented Windows cuDNN shutdown workaround.",flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        # Windows ExitProcess (including os._exit) still runs faulty DLL detach
        # callbacks here. TerminateProcess skips those callbacks for THIS process
        # only. All task files are closed; Windows releases the remaining handles.
        kernel=ctypes.WinDLL("kernel32",use_last_error=True)
        kernel.GetCurrentProcess.restype=ctypes.c_void_p
        kernel.TerminateProcess.argtypes=[ctypes.c_void_p,ctypes.c_uint]
        if not kernel.TerminateProcess(kernel.GetCurrentProcess(),0):
            raise ctypes.WinError(ctypes.get_last_error())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","train","predict"])
    args=parser.parse_args()
    {"prepare":prepare,"train":train,"predict":predict}[args.action]()
    if args.action=="train":
        finish_windows_cuda_training()
