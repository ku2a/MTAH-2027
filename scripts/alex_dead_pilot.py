"""Cheap component pilot; D episode F1 is diagnostic, not possession spellF1.

Train M1 versus M1 + first DFL; test M2 and second DFL. M3 is a final
same-session check, historically reused development data, not a virgin test.
"""
import argparse
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/explore'),str(ROOT/'src')]
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ['MTAH_ALLOW_PUBLIC_GT']='0'
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,brier_score_loss
import external_dead as ed
from deadlib import dead_features,truncate_like
from dfl_emissions import barath_counts
from hmm3 import dead_only
from external_metrics import dead_episodes_by_period
import make_submission as ms


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--final',action='store_true')
    args=ap.parse_args()
    counts=barath_counts()
    ids=ed.dfl_lib.MATCHES
    train_d='D'+ids[0]
    tests=['M3'] if args.final else ['M2','D'+ids[1]]
    allids={m[0] for m in ed._matches(('metrica','dfl'),())}
    rows=[]
    models={}
    for name,allowed in [('M',{'M1'}),('MD',{'M1',train_d})]:
        models[name]=ed.train_dead_model(counts,sources=('metrica','dfl'),
                    exclude=tuple(allids-allowed),step=25,max_iter=50)
        print(name,'trained with',sorted(allowed),flush=True)
    for ident in tests:
        match=next(m for m in ed._matches(('metrica','dfl'),()) if m[0]==ident)
        g=ed._load_fresh(match[1],match[2]); pitch=ed.metrica_lib.PITCH if ident.startswith('M') else g.info['pitch']
        gt=g.dead; valid=np.isin(g.period,(1,2))
        if ident.startswith('D'): valid &= g.status>=0
        for degraded in (False,True):
            xy=truncate_like(g.xy,counts,rng=np.random.default_rng(700+tests.index(ident))) if degraded else g.xy
            for name,(clf,prior) in models.items():
                probs=np.full(len(gt),np.nan)
                pred=np.zeros(len(gt),bool)
                for part in (1,2):
                    ix=np.flatnonzero(g.period==part)
                    a,b=ix[0],ix[-1]+1
                    X=dead_features(xy[a:b],g.team,pitch,windows_s=ed.WINDOWS_S).values
                    probs[a:b]=clf.predict_proba(X)[:,1]
                    # Fixed production prior isolates emission changes.
                    pred[a:b]=dead_only(probs[a:b],ms.PRIOR_D,**ms.D_PARAMS)
                periods=[(int(ix[0]),int(ix[-1])+1) for part in (1,2) if len(ix:=np.flatnonzero(g.period==part))]
                ep=dead_episodes_by_period(gt,pred,valid,periods)
                rows.append(dict(match=ident,model=name,degraded=degraded,
                    auc=roc_auc_score(gt[valid],probs[valid]),
                    brier=brier_score_loss(gt[valid],probs[valid]),
                    episode_f1=ep['f1'],episode_precision=ep['prec'],episode_recall=ep['rec'],
                    start_error_s=ep['start_err'],end_error_s=ep['end_err'],training_prior=prior))
            print(ident,'degraded',degraded,'complete',flush=True)
        del g,xy
    out=ROOT/'out/alex';out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(rows)
    df.to_csv(out/('dead-pilot-final.csv' if args.final else 'dead-pilot.csv'),index=False)
    print(df.round(4).to_string(index=False),flush=True)


if __name__=='__main__': main()
