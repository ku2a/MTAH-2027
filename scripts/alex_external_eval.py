"""Paired external pilot with one-seed v7b-style team models and alternative dead models.

All labelled target matches are excluded from training. These repeatedly studied matches
are development validation, never a virgin test. Outputs contain aggregate metrics only.
"""
import argparse
import gc
import hashlib
import json
import joblib
import sklearn
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'scripts/explore'), str(ROOT/'src')]
os.environ['MTAH_ALLOW_PUBLIC_GT'] = '0'
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import dfl_emissions as de
import featlib
from common import pm
from deadlib import dead_features, truncate_like
from exp026_metrica_features import as_tracking, free_families, ball_families, periods_of
from external_metrics import dead_episodes_by_period
import make_submission as ms
from metrica_lib import load_game, PITCH
from rv03_metrica_official_gt import official_style_gts
from external_dead import train_dead_model

OUT = ROOT/'out/alex/external'


def team_models(exclude, counts):
    """Train only on other matches, without random frame validation for early stopping."""
    gids = [g for g in de.GIDS if 'D'+g != exclude]
    tag = de._degrade_tag(counts)
    keys = [de._match_key(g, tag) for g in gids]
    model_key=hashlib.sha256(repr((keys,'strict-pilot-200-seed0-v1',sklearn.__version__)).encode()).hexdigest()[:24]
    cache=OUT/f'team_{model_key}.joblib'
    OUT.mkdir(parents=True,exist_ok=True)
    if cache.exists():
        return joblib.load(cache)
    mats = [de._match_features(g, k, counts) for g, k in zip(gids, keys)]
    rows = de._training_rows(mats)
    del mats
    # One fixed seed is a cheap pilot, not a claim to reproduce the three-seed v7b ensemble.
    models = {}
    for kind, X, y in [('free', rows['Xf'], rows['yf']), ('ball', rows['Xb'], rows['yb'])]:
        models[kind] = HistGradientBoostingClassifier(max_iter=200, random_state=0,
                                                     early_stopping=False).fit(X, y)
    joblib.dump((models,rows['prior']),cache,compress=3)
    return models, rows['prior']


def metrics(gt, pred, periods=None):
    periods = periods or [(0, len(gt))]
    runs = [(a+s,a+e) for a,b in periods for s,e in pm.valid_runs(gt[a:b])]
    filled = pm.fill_abstentions(pred, runs)
    gs, ps = pm.possession_spells(gt, runs), pm.possession_spells(filled, runs)
    ov = pm.spell_overlaps(gs, ps)
    hit = pm.matched_gt_flags(ov, len(gs), 0.5)
    short = np.array([b-a < 125 for a,b,k in gs])
    ep = dead_episodes_by_period(gt == 2, pred == 2, gt != 3, periods)
    cm = pm.scored_confusion(pm.confusion(gt, pred))
    return dict(spellF1=pm.spell_scores(gt, filled, runs)['mean_f1'], macroF1=pm.macro_f1(cm),
                short_recall=float(hit[short].mean()) if short.any() else np.nan,
                n_true=len(gs), n_pred=len(ps), dead_episode_f1=ep['f1'],
                dead_start_error_s=ep['start_err'], dead_end_error_s=ep['end_err'])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--matches', nargs='+', default=['M1','M2'])
    ap.add_argument('--dead-variants', nargs='+', choices=['metrica','mixed'], default=['metrica','mixed'])
    ap.add_argument('--masks', type=int, choices=(1,4), default=1)
    ap.add_argument('--dead-pilot', action='store_true', help='One DFL training match, step25, 50 iterations')
    args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    metadata={'args':vars(args),'sklearn':sklearn.__version__,
              'code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                             (Path(__file__),ROOT/'scripts/external_dead.py',ROOT/'scripts/external_metrics.py',
                              ROOT/'scripts/make_submission.py')},
              'team_recipe':'one seed 0, max_iter200, early_stoppingFalse',
              'dead_prior':'fixed 0.352, emission ablation'}
    (OUT/'run-config.json').write_text(json.dumps(metadata,indent=2))
    counts=de.barath_counts()
    models=None
    for ident in args.matches:
        if ident.startswith('M'):
            g=load_game(int(ident[1:])); pitch=PITCH; periods=periods_of(g)
            xy=truncate_like(g.xy,counts,rng=np.random.default_rng(2000+int(ident[1:])))
            import copy
            gd=copy.copy(g); gd.xy=xy
            tr=as_tracking(gd)
            with de._dfl_globals(tr, periods):
                Xf,nf=free_families(tr)
                Xb=None
            gts,_=official_style_gts(g)
            # Native missingness is a provider artifact: never feed it as a dead feature.
            native=np.isfinite(g.ball).all(1)
            models,prior=team_models(None,counts)
        else:
            gid=ident[1:]; g=de.dfl_lib.load_game(gid); pitch=g.info['pitch']; periods=periods_of(g)
            d=de._match_features(gid,de._match_key(gid,de._degrade_tag(counts)),counts)
            Xf,Xb=d['X_free'],d['X_ball']; native=d['native']; gts={'provider':d['codes'].copy()}
            gts['provider'][~d['play'] | (g.status<0)]=3
            xy=truncate_like(de.smooth_players(g.xy),counts,
                             rng=np.random.default_rng(de.DEGRADE_SEED0+de.GIDS.index(gid)))
            models,prior=team_models(ident,counts)
        # Recompute ball features AFTER hiding observations, including their temporal context.
        # Thus a hidden observation cannot leak through a neighboring visible feature.
        bt=featlib.load_tracking()
        bv=bt.balon_visible[featlib.play_mask(bt.n_frames)]
        pf=models['free'].predict_proba(Xf)[:,1]
        emissions=[]
        import types
        for shift in (0,15000,30000,45000)[:args.masks]:
            vis=bv[(np.arange(len(g.period))+shift)%len(bv)] & native
            ball=de.clean_ball(g.ball) if ident.startswith('D') else g.ball
            masked=np.where(vis[:,None],ball,np.nan)
            tx,tt=(de.pack_teams(xy,g.team) if ident.startswith('D') else (xy,g.team))
            target=as_tracking(types.SimpleNamespace(xy=tx,team=tt,ball=masked,period=g.period))
            with de._dfl_globals(target, periods):
                Xbm,_=ball_families()
            pb=models['ball'].predict_proba(Xbm)[:,1]
            pv=ms._sigmoid(ms._logit(pb)+ms._logit(pf)-ms._logit(prior))
            emissions.append((shift,vis,pv))
            del Xbm,target
        rows=[]
        for dead_variant in args.dead_variants:
            sources=('metrica',) if dead_variant=='metrica' else ('metrica','dfl')
            excluded=(ident,)
            if args.dead_pilot:
                excluded += tuple('D'+g for g in de.GIDS[1:])
            clf,_=train_dead_model(counts,sources=sources,exclude=excluded,
                                   step=25 if args.dead_pilot else 5,
                                   max_iter=50 if args.dead_pilot else 300)
            pdg=np.full(len(g.period),np.nan)
            for a,b in periods:
                pdg[a:b]=clf.predict_proba(dead_features(xy[a:b],g.team,pitch,windows_s=ms.V6_WINDOWS_S).values)[:,1]
            for shift,vis,pv in emissions:
                for temp in (0.6,0.85):
                    for ball_out_enabled in (False,True):
                        ball=g.ball; L,W=pitch
                        bo=((ball[:,0]<-1)|(ball[:,0]>L+1)|(ball[:,1]<-1)|(ball[:,1]>W+1))
                        m=dict(p_vis=pv,p_free=pf,p_dead=pdg,prior=prior,temp=temp,periods=periods,
                               ball_out=bo if ball_out_enabled else np.zeros(len(bo),bool))
                        pred=ms.decode(m,vis)
                        for convention,gt in gts.items():
                            rows.append(dict(match=ident,dead=dead_variant,mask=shift,temp=temp,
                                             ball_out=ball_out_enabled,convention=convention,**metrics(gt,pred,periods)))
            pd.DataFrame(rows).to_csv(OUT/f'{ident}.csv',index=False)
            print(ident,dead_variant,'complete; aggregate results saved',flush=True)
        df=pd.DataFrame(rows)
        print(df.groupby(['dead','temp','ball_out','convention'])[['spellF1','macroF1']].mean().round(4).to_string(),flush=True)
        del Xf,Xb,g,xy; gc.collect()


if __name__=='__main__':
    main()
