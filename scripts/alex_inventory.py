"""Local asset audit: emit aggregate metadata only, never rows or media extracts."""
import json
import re
import subprocess
import imageio_ffmpeg
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mtah_2027 import atd


def main():
    result={}
    for source in ('tactical','broadcast'):
        folder=Path(atd.source_dir(source))
        tr=atd.load(source)
        visible=tr.balon_visible
        counts=np.isfinite(tr.xy[...,0]).sum(1)
        row=dict(frames=tr.n_frames,slots=tr.xy.shape[1],ball_visible=float(visible.mean()),
                 player_count_percentiles=np.percentile(counts,[5,50,95]).tolist(),
                 held_player_fraction=float((np.isfinite(tr.xy[...,0]) & ~np.isfinite(tr.velocidad)).mean()))
        starts=np.flatnonzero(np.diff(np.r_[False,~visible,False].astype(int))==1)
        stops=np.flatnonzero(np.diff(np.r_[False,~visible,False].astype(int))==-1)
        row['ball_gap_seconds_percentiles']=np.percentile((stops-starts)/25,[50,90,100]).tolist()
        if source=='tactical':
            graded=np.zeros(tr.n_frames,bool)
            for a,b in ((11185,90652),(110808,190198)): graded[a:b]=True
            row['graded_ball_visible']=float(visible[graded].mean())
        try:
            video=Path(atd.video_path(source))
            row['video_bytes']=video.stat().st_size
            probe=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-i',str(video)],
                                 capture_output=True,check=False).stderr.decode(errors='replace')
            fps=re.search(r'(\d+(?:\.\d+)?) fps',probe)
            sample=re.search(r'Audio:.*?(\d+) Hz',probe)
            row['video_fps']=float(fps[1]) if fps else None
            row['audio_sample_rate']=int(sample[1]) if sample else None
        except FileNotFoundError:
            row['video_bytes']=None
        hs=list(folder.glob('*homography.csv'))
        if hs:
            h=pd.read_csv(hs[0])
            row['homography_rows']=len(h)
            row['homography_valid_fraction']=float(h['valid'].mean())
            row['homography_index_aligned']=bool(np.array_equal(h['frame'],np.arange(len(h))))
            good=h['valid'].astype(bool)
            row['reprojection_error_percentiles']=np.nanpercentile(h.loc[good,'reprojection_error'],[50,95]).tolist()
        result[source]=row
    out=ROOT/'out/alex/inventory.json';out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
