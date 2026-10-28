"""Local, streaming inference with the official SoccerNetBall T-DEED checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "out/structured"
REPO = ROOT / "out/third_party/tdeed"


def displaced_scores(logits, displacement):
    """Equivalent to upstream maximum aggregation, without GPU scalar synchronizations."""
    logits = logits[:, :13].astype(np.float64)
    prob = np.exp(logits - logits.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    destination = np.clip(np.arange(len(prob)) - np.rint(displacement).astype(int), 0, len(prob)-1)
    output = np.zeros_like(prob, dtype=np.float32)
    np.maximum.at(output, destination, prob)
    return output


def load_model(device):
    import torch
    import timm
    sys.path.insert(0, str(REPO))
    from model.model import TDEEDModel
    config = json.loads((REPO / "config/SoccerNetBall/SoccerNetBall_challenge2.json").read_text())
    config["crop_dim"] = None
    factory = timm.create_model
    # The published full checkpoint includes the CNN; an ImageNet download is unnecessary.
    with patch.object(timm, "create_model", lambda name, **kw: factory(name, pretrained=False)):
        model = TDEEDModel.Impl(SimpleNamespace(**config))
    model.update_pred_head([13, 18])
    model.load_state_dict(torch.load(BASE / "tdeed.pt", map_location="cpu", weights_only=True), strict=True)
    return model.eval().to(device), config


def extract(max_clips=None, height=448):
    import torch
    import cv2
    from mtah_2027.multimodal_features import ffmpeg, read_exact
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, config = load_model(device)
    width = round(height * 16 / 9 / 2) * 2
    video = ROOT / "raw/tactical/BAR-ATH_tactical.mp4"
    cap = cv2.VideoCapture(str(video))
    n_frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if abs(fps-25) > .01:
        raise ValueError("Expected the 25-fps tactical reference")
    n = (n_frames+1)//2
    checkpoint_hash = hashlib.sha256((BASE/"tdeed.pt").read_bytes()).hexdigest()
    cache = BASE / ("video_smoke.npz" if max_clips else "video.npz")
    sums, counts = np.zeros((n,13), np.float32), np.zeros(n, np.int32)
    first = 0
    if cache.exists():
        with np.load(cache) as z:
            if int(z["height"]) != height or str(z["checkpoint_sha256"]) != checkpoint_hash:
                raise ValueError("Cache configuration mismatch")
            if bool(z["complete"]):
                print("T-DEED cache already complete", flush=True)
                return
            sums, counts, first = z["sums"], z["counts"], int(z["next_start"])
    cmd = [ffmpeg(), "-v", "error", "-threads", "2", "-ss", str(first*2/25), "-i", str(video),
           "-an", "-vf", f"select=not(mod(n\\,2)),scale={width}:{height}", "-vsync", "0",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    started, processed = time.perf_counter(), 0
    frames, start = [], first
    def save(complete=False):
        np.savez_compressed(cache, sums=sums, counts=counts, next_start=start, complete=complete,
                            height=height, checkpoint_sha256=checkpoint_hash,
                            classes=np.array(["BACKGROUND"]+(REPO/"data/soccernetball/class.txt").read_text().splitlines()))
    try:
        while start < n:
            while len(frames) < 100:
                raw = read_exact(process.stdout, width*height*3)
                if raw is None:
                    break
                frames.append(np.frombuffer(raw, np.uint8).reshape(height,width,3))
            if not frames:
                if start < n:
                    raise RuntimeError("Video decoder ended before all reference frames were covered")
                break
            valid = len(frames)
            batch = np.stack(frames + [frames[-1]]*(100-valid)).transpose(0,3,1,2).copy()
            x = torch.as_tensor(batch, device=device).unsqueeze(0).float()
            with torch.inference_mode(), torch.autocast(device_type=device, enabled=device=="cuda"):
                outputs, _ = model(x, inference=True)
            logits = outputs["im_feat"][0].float().cpu().numpy()
            shift = outputs["displ_feat"][0].float().cpu().numpy()
            score = displaced_scores(logits,shift)[:valid]
            end = min(n,start+valid)
            sums[start:end] += score[:end-start]
            counts[start:end] += (score[:end-start].sum(1)>0)
            processed += 1
            if start+valid >= n:
                start = n
            else:
                start += 50
                frames = frames[50:]
            if processed % 25 == 0 or start >= n or (max_clips and processed >= max_clips):
                elapsed = time.perf_counter()-started
                print(f"T-DEED {start}/{n} sampled frames; {elapsed:.1f}s; {processed/elapsed:.2f} clips/s",flush=True)
                save(start>=n)
            if max_clips and processed>=max_clips:
                break
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.terminate()
        process.wait()
    if start >= n:
        manifest = {"frames":n_frames,"sample_stride":2,"clip_length":100,"hop":50,
                    "resolution":[width,height],"seconds":time.perf_counter()-started,
                    "checkpoint_sha256":checkpoint_hash,"config":config,
                    "missing_score_frames":int((counts==0).sum())}
        (BASE/"video_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


def focused():
    """Native-resolution verification at algorithmic candidate stoppage boundaries."""
    import torch
    from mtah_2027.atd import load
    from mtah_2027.multimodal import baseline_module
    from mtah_2027.multimodal_features import ffmpeg,read_exact
    torch.set_num_threads(2)
    torch.manual_seed(0)
    tr=load()
    active=baseline_module().mascara_evaluada(tr.n_frames)
    with np.load(ROOT/"out/controlnet/probabilities.npz") as z:
        dead=z["selected"][:,2]>.5
    centers=list(np.flatnonzero(dead[1:]!=dead[:-1])*5+5)
    outside=tr.balon_visible & ((tr.balon[:,0]<0)|(tr.balon[:,0]>1)|(tr.balon[:,1]<0)|(tr.balon[:,1]>1))
    centers.extend(np.flatnonzero(outside & ~np.r_[False,outside[:-1]]).tolist())
    module=baseline_module()
    centers.extend(e["inicio"] for e in module.cargar_reanudaciones(module.SMART_TAGGING_PATH))
    # Keep centers at least four seconds apart; this is based on automatic inputs only.
    selected=[]
    for center in sorted(set(int(c) for c in centers if 0<=c<tr.n_frames and active[c])):
        if not selected or center-selected[-1]>=100:
            selected.append(center)
    starts=np.unique([2*max(0,c//2-50) for c in selected])
    n=(tr.n_frames+1)//2
    path=BASE/"video_focused.npz"
    sums=np.zeros((n,13),np.float32);counts=np.zeros(n,np.int32);done=0
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(starts,z["starts"])
            sums,counts,done=z["sums"],z["counts"],int(z["done"])
            if bool(z["complete"]):
                print("Native-resolution video cache already complete",flush=True)
                return
    device="cuda" if torch.cuda.is_available() else "cpu"
    model,_=load_model(device)
    width,height=796,448
    started=time.perf_counter()
    video=ROOT/"raw/tactical/BAR-ATH_tactical.mp4"
    print(f"T-DEED native-resolution verification: {len(starts)} automatic candidate windows",flush=True)
    for k,start in enumerate(starts):
        if k<done:
            continue
        command=[ffmpeg(),"-v","error","-threads","2","-ss",str(start/25),"-i",str(video),
                 "-an","-vf",f"select=not(mod(n\\,2)),scale={width}:{height}","-vsync","0",
                 "-frames:v","100","-f","rawvideo","-pix_fmt","rgb24","pipe:1"]
        proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        frames=[]
        try:
            while (raw:=read_exact(proc.stdout,width*height*3)) is not None:
                frames.append(np.frombuffer(raw,np.uint8).reshape(height,width,3))
        finally:
            proc.stdout.close()
            error=proc.stderr.read().decode(errors="replace")
            if proc.wait()!=0:
                raise RuntimeError(f"Focused video decoding failed: {error}")
        if not frames:
            raise RuntimeError("Empty focused video window")
        valid=len(frames)
        batch=np.stack(frames+[frames[-1]]*(100-valid)).transpose(0,3,1,2).copy()
        with torch.inference_mode(),torch.autocast(device_type=device,enabled=device=="cuda"):
            pred,_=model(torch.as_tensor(batch,device=device).unsqueeze(0).float(),inference=True)
        score=displaced_scores(pred["im_feat"][0].float().cpu().numpy(),pred["displ_feat"][0].float().cpu().numpy())[:valid]
        a=start//2;b=min(n,a+valid)
        sums[a:b]+=score[:b-a];counts[a:b]+=(score[:b-a].sum(1)>0)
        if (k+1)%10==0 or k+1==len(starts):
            np.savez_compressed(path,sums=sums,counts=counts,starts=starts,done=k+1,complete=k+1==len(starts),
                                resolution=np.array([width,height]))
            print(f"T-DEED native {k+1}/{len(starts)} windows; {time.perf_counter()-started:.1f}s",flush=True)
    (BASE/"video_focused_manifest.json").write_text(json.dumps({"windows":len(starts),
        "resolution":[width,height],"seconds":time.perf_counter()-started,
        "candidate_sources":["automatic tracking ball outside","ControlNet dead transitions","automatic SET PIECES tags"],
        "used_human_labels":False},indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-clips",type=int)
    parser.add_argument("--height",type=int,default=448)
    parser.add_argument("--focused",action="store_true")
    args=parser.parse_args()
    focused() if args.focused else extract(args.max_clips,args.height)
