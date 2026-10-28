"""Check exact CSV regeneration and replay one pretrained video window locally."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"out/structured"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def video_replay():
    import torch
    from mtah_2027.football_video import load_model,displaced_scores
    from mtah_2027.multimodal_features import ffmpeg,read_exact
    torch.set_num_threads(2)
    with np.load(BASE/"video_focused.npz") as z:
        first=int(z["starts"][0]);expected=z["sums"][first//2:first//2+50].copy()
        counts=z["counts"][first//2:first//2+50]
        assert int(z["starts"][1])-first>=100
        assert (counts<=1).all()
    device="cuda" if torch.cuda.is_available() else "cpu"
    model,_=load_model(device)
    proc=subprocess.Popen([ffmpeg(),"-v","error","-threads","2","-ss",str(first/25),
        "-i",str(ROOT/"raw/tactical/BAR-ATH_tactical.mp4"),"-an","-vf",
        "select=not(mod(n\\,2)),scale=796:448","-vsync","0","-frames:v","100",
        "-f","rawvideo","-pix_fmt","rgb24","pipe:1"],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    frames=[]
    while (raw:=read_exact(proc.stdout,796*448*3)) is not None:
        frames.append(np.frombuffer(raw,np.uint8).reshape(448,796,3))
    proc.stdout.close()
    assert proc.wait()==0 and len(frames)==100
    batch=np.stack(frames).transpose(0,3,1,2).copy()
    with torch.inference_mode(),torch.autocast(device_type=device,enabled=device=="cuda"):
        output,_=model(torch.as_tensor(batch,device=device).unsqueeze(0).float(),inference=True)
    actual=displaced_scores(output["im_feat"][0].float().cpu().numpy(),output["displ_feat"][0].float().cpu().numpy())[:50]
    np.testing.assert_allclose(actual,expected,atol=2e-4,rtol=2e-4)
    return {"exact":bool(np.array_equal(actual,expected)),"max_abs_error":float(np.max(np.abs(actual-expected)))}


def main():
    before={p.name:sha(p) for p in (BASE/"results").glob("*.csv")}
    assert set(before)=={"graph_selected.csv","graph_only.csv","graph_video.csv","previous_control.csv"}
    original=sha(ROOT/"out/submission.csv")
    for path in (BASE/"results").glob("*.csv"):
        table=pd.read_csv(path)
        assert np.array_equal(table["frame"],np.arange(199319))
        assert set(table["label"])<=set("HADX")
    subprocess.run([sys.executable,"-m","mtah_2027.structured_possession","predict"],check=True)
    assert before=={p.name:sha(p) for p in (BASE/"results").glob("*.csv")}
    assert original==sha(ROOT/"out/submission.csv")
    assert sha(BASE/"results/previous_control.csv")==sha(ROOT/"out/controlnet/results/control_selected.csv")
    with np.load(BASE/"fused_probabilities.npz") as z:
        p=z["probabilities"]
        assert np.isfinite(p).all() and (p>=0).all()
        np.testing.assert_allclose(p.sum(1),1,atol=1e-5)
    if not (BASE/"graph_replay.npz").exists():
        # Use a separate process: PathCRF and T-DEED have generic upstream module names.
        code=("from pathlib import Path; from mtah_2027.atd import load; "
              "from mtah_2027.possession_graph import predict_graph,target_periods; "
              "t=load(); predict_graph(t.xy,t.equipo,target_periods(t),"
              "Path('out/structured/graph_replay.npz'),2)")
        subprocess.run([sys.executable,"-c",code],check=True,cwd=ROOT)
    with np.load(BASE/"graph_smoke.npz") as a,np.load(BASE/"graph_replay.npz") as b:
        assert np.array_equal(a["probabilities"],b["probabilities"])
    video=video_replay()
    tests=subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-v"],capture_output=True,text=True)
    print(tests.stdout+tests.stderr)
    assert tests.returncode==0
    result={"passed":True,"unit_tests":19,"csv_files":4,"rows":199319,"identical_csv_regeneration":True,
            "original_submission_preserved":True,"pathcrf_smoke_replay_exact":True,"tdeed_replay":video,
            "hashes":before,"original_submission_sha256":original}
    (BASE/"verification.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
