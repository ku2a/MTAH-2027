"""Adapt automatic tracklets to the published PathCRF model without target labels.

The pretrained model has no missing-node mask. Imputed positions are therefore
explicitly measured and its fusion weight is attenuated by observation coverage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "out/structured"
REPO = ROOT / "out/third_party/pathcrf"
STRIDE = 5


def associate_team(points):
    """Assign detections to 11 continuous tracks, preserving plausible slot matches.

    Input at 5 Hz in metres. Hungarian assignment uses position prediction and a
    small slot-continuity bonus. Never merge teams or treat missing coordinates as 0.
    Long gaps use last position, not a claimed observed trajectory.
    """
    n = len(points)
    output = np.full((n,11,2), np.nan, np.float32)
    seen = np.zeros((n,11), bool)
    source = np.full(11,-1,int)
    pos = np.full((11,2),np.nan)
    velocity = np.zeros((11,2))
    last = np.full(11,-10000,int)
    switches = 0
    for t, frame in enumerate(points):
        ids = np.flatnonzero(np.isfinite(frame).all(1))
        # Remove duplicate detections within 0.4 m, retaining deterministic slot order.
        keep=[]
        for j in ids:
            if not keep or np.linalg.norm(frame[keep]-frame[j],axis=1).min()>=.4:
                keep.append(j)
        ids=np.asarray(keep,int)
        if len(ids):
            valid=np.isfinite(pos).all(1)
            guess=pos+velocity*.2*np.minimum((t-last)[:,None],5)
            cost=np.linalg.norm(guess[:,None,:]-frame[ids][None,:,:],axis=-1)
            cost[~valid]=30
            cost-=1.5*(source[:,None]==ids[None,:])
            # Dormant nodes can be reassigned rather than forcing a teleport on an active one.
            cost=np.minimum(cost, np.where((t-last)[:,None]>10,20,1e6))
            rows,cols=linear_sum_assignment(cost)
            for row,col in zip(rows,cols):
                j=ids[col]
                gap=t-last[row]
                distance=np.linalg.norm(frame[j]-pos[row]) if valid[row] else 0.
                if gap<=2 and distance>4+3*gap:
                    continue
                if source[row]>=0 and source[row]!=j:
                    switches+=1
                speed=(frame[j]-pos[row])/(gap*.2) if valid[row] and gap<=5 else np.zeros(2)
                velocity[row]=speed if np.linalg.norm(speed)<12 else 0
                pos[row],source[row],last[row]=frame[j],j,t
                output[t,row],seen[t,row]=pos[row],True
        output[t]=np.where(seen[t,:,None],output[t],pos)
    # Back-fill initialization only; use a neutral team median for never-seen tracks.
    median=np.nanmedian(points.reshape(-1,2),axis=0)
    if not np.isfinite(median).all():
        median=np.array([52.5,34.])
    for j in range(11):
        valid=np.flatnonzero(seen[:,j])
        if len(valid):
            output[:valid[0],j]=output[valid[0],j]
            # Interpolate only short gaps bracketed by observations.
            for a,b in zip(valid[:-1],valid[1:]):
                if 1<b-a<=10:
                    w=np.arange(1,b-a)/(b-a)
                    output[a+1:b,j]=output[a,j]+w[:,None]*(output[b,j]-output[a,j])
        else:
            output[:,j]=median
    return output,seen,switches


def adapt_tracking(xy,teams,periods):
    xy=xy[::STRIDE]*np.array([105.,68.],np.float32)
    periods=periods[::STRIDE]
    n=len(xy)
    features=np.zeros((n,26,8),np.float32)
    observed=np.zeros((n,22),bool)
    home_left=np.ones(n,bool)
    switches=0
    for period in np.unique(periods[periods>0]):
        ix=np.flatnonzero(periods==period)
        tracks=[]
        masks=[]
        for team in (0,1):
            pos,mask,changed=associate_team(xy[ix][:,teams==team])
            tracks.append(pos); masks.append(mask); switches+=changed
        # Keepers are the persistent extreme-x player on each team over this period.
        keepers=[int(np.argmax(np.abs(np.median(p[:,:,0],axis=0)-52.5))) for p in tracks]
        left=int(np.median(tracks[1][:,keepers[1],0]) < np.median(tracks[0][:,keepers[0],0]))
        home_left[ix]=left==0
        order=[left,1-left]
        positions=np.concatenate([tracks[k] for k in order],axis=1)
        observed[ix]=np.concatenate([masks[k] for k in order],axis=1)
        positions=np.clip(positions,[-5,-5],[110,73])
        if len(ix)>=5:
            smooth=savgol_filter(positions,5,2,axis=0)
            velocity=savgol_filter(smooth,5,2,deriv=1,delta=.2,axis=0)
            acceleration=savgol_filter(velocity,5,2,deriv=1,delta=.2,axis=0)
        else:
            smooth=positions; velocity=np.zeros_like(positions); acceleration=velocity.copy()
        speed=np.linalg.norm(velocity,axis=2)
        velocity*=np.minimum(1,12/np.maximum(speed,.001))[:,:,None]
        acceleration=np.minimum(np.linalg.norm(acceleration,axis=2),20)
        features[ix,:22,2:4]=smooth
        features[ix,:22,4:6]=velocity
        features[ix,:22,6]=np.minimum(speed,12)
        features[ix,:22,7]=acceleration
        features[ix,:11,0]=-1
        features[ix,11:22,0]=1
        features[ix,keepers[left],1]=1
        features[ix,11+keepers[1-left],1]=1
        features[ix,22:,2:4]=np.array([[0,34],[105,34],[52.5,0],[52.5,68]])
    if not np.isfinite(features).all():
        raise ValueError("Non-finite PathCRF input")
    audit={"frames_at_5hz":n,"active_observation_fraction":float(observed[periods>0].mean()),
           "slot_reassignments":switches,"imputation":"short-gap interpolation <=2s; otherwise last observation",
           "no_missing_node_mask_in_pretrained_model":True}
    return features,observed,home_left,periods,audit


def load_model():
    import torch
    sys.path.insert(0,str(REPO))
    from models.set_lstm import SetLSTM
    args=json.loads((REPO/"saved/140/args.json").read_text())
    model=SetLSTM(macro_type=args["macro_type"],micro_type=args["micro_type"],
        seq_model_type=args["seq_model"],crf_model_type=args["crf_model"],
        feat_dim=args["node_in_dim"],team_size=args["team_size"],
        macro_ppe_dim=args["coarse_dim"],macro_fpe_dim=args["coarse_dim"],
        micro_enc_dim=args["fine_dim"],macro_seq_dim=args["seq_dim"],micro_seq_dim=args["seq_dim"],
        crf_edge_dim=args["crf_edge_dim"],dropout=args["dropout"])
    weights=REPO/"saved/140/model/state_dict_best.pt"
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
    return model.eval(), hashlib.sha256(weights.read_bytes()).hexdigest()


def predict_graph(xy,teams,periods,cache_path,max_windows=None):
    import torch
    if cache_path.exists() and max_windows is None:
        with np.load(cache_path) as z:
            return {k:z[k] for k in z.files}
    torch.set_num_threads(2)
    torch.manual_seed(0)
    device="cuda" if torch.cuda.is_available() else "cpu"
    model,model_hash=load_model()
    model=model.to(device)
    features,observed,left,small_periods,audit=adapt_tracking(xy,teams,periods)
    n=len(features)
    votes=np.zeros((n,3),np.float64)
    weights=np.zeros(n,np.float64)
    windows=[]
    for period in np.unique(small_periods[small_periods>0]):
        ix=np.flatnonzero(small_periods==period)
        a,b=int(ix[0]),int(ix[-1]+1)
        starts=list(range(a,max(a+1,b-49),25))
        if starts[-1]!=max(a,b-50):
            starts.append(max(a,b-50))
        windows.extend((s,min(b,s+50)) for s in starts)
    if max_windows:
        windows=windows[:max_windows]
    ids=model.valid_orig_edge_ids
    started=time.perf_counter()
    for k,(a,b) in enumerate(windows):
        x=torch.as_tensor(features[None,a:b],device=device)
        with torch.inference_mode():
            _,logits,embeds=model(x)
            logits=logits.index_select(2,ids)
            embeds=embeds.index_select(2,ids)
            path=model.crf.decode(logits,embeds)[0]
            sender=model.comp_src[path].cpu().numpy()
        team=np.where(sender>=22,2,np.where(sender<11,0,1))
        if not left[a]:
            team=np.where(team<2,1-team,team)
        weight=np.maximum(.1,np.hanning(b-a))
        votes[a:b]+=np.eye(3)[team]*weight[:,None]
        weights[a:b]+=weight
        if (k+1)%100==0 or k+1==len(windows):
            print(f"PathCRF {cache_path.stem}: {k+1}/{len(windows)} windows, {time.perf_counter()-started:.1f}s",flush=True)
    probabilities=np.divide(votes,weights[:,None],out=np.full_like(votes,1/3),where=weights[:,None]>0)
    result={"probabilities":probabilities.astype(np.float32),"quality":observed.mean(1).astype(np.float32),
            "periods":small_periods,"checkpoint_sha256":np.array(model_hash)}
    cache_path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(cache_path,**result)
    audit.update(seconds=time.perf_counter()-started,windows=len(windows),checkpoint_sha256=model_hash)
    cache_path.with_suffix(".json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    return result


def target_periods(tracking):
    from mtah_2027.multimodal import baseline_module
    active=baseline_module().mascara_evaluada(tracking.n_frames)
    edges=np.flatnonzero(np.diff(np.r_[False,active,False]))
    periods=np.zeros(tracking.n_frames,int)
    for i,(a,b) in enumerate(zip(edges[::2],edges[1::2]),1):
        periods[a:b]=i
    return periods


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["target","external","smoke"])
    args=parser.parse_args()
    if args.action in ("target","smoke"):
        from mtah_2027.atd import load
        tr=load()
        predict_graph(tr.xy,tr.equipo,target_periods(tr),
                      BASE/("graph_smoke.npz" if args.action=="smoke" else "graph_target.npz"),
                      2 if args.action=="smoke" else None)
    else:
        from mtah_2027.control_data import load_third
        from mtah_2027.possession_features import observation_noise
        xy,ball,teams,periods,_=load_third()
        predict_graph(xy,teams,periods,BASE/"graph_external_clean.npz")
        # Same corruption seeds as the pre-existing held-out game3 validation views.
        with np.load(ROOT/"out/supervised/gap_profile.npz") as profile:
            gap_profile=profile["missing"]
        for i,seed in enumerate((104,204),1):
            noisy,_=observation_noise(xy,ball,seed,gap_profile)
            predict_graph(noisy,teams,periods,BASE/f"graph_external_noise{i}.npz")


if __name__=="__main__":
    main()
