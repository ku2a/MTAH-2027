"""exp-059 (XT1 + XT2): team emissions trained on the REAL DFL provider labels, judged on DFL.

Today P_ball / P_free are GBMs trained within each match on pseudo-labels (nearest player to the ball).
Here the labels are the provider codes (0 = H, 1 = A) of the OTHER DFL matches (leave-one-match-out):

  P_free_real  HistGB on X_free (166 cols), rows = alive frames (codes 0/1) of the 6 training matches,
               every STEP-th frame, label = provider code == 1.
  P_ball_real  HistGB on X_ball (54 cols), rows = alive frames with native ball of the 6 training matches.

Variants (decoded with exp057's v6 decoder and dead model p_dead_w8, T 0.85, ball_out on, donor masks):
  v6          reference: current p_free, p_ball = logit blend of base and mid (exp057 judge)
  R_ball      p_ball = P_ball_real, p_free = v6's
  R_free      p_free = P_free_real, p_ball = v6's ball blend
  R_both      both real
  R_both_blend  ball logit = 0.5 P_ball_real + 0.5 v6's ball blend; p_free real
The logit combination uses the training-set share of away among alive frames (per fold) as prior, and the
decoder receives the same prior for the real variants (v6 keeps its own pseudo-label prior).

Stages (one python process at a time, OMP_NUM_THREADS=2):
    python scripts/explore/exp059_dfl_real_labels.py fit [gid ...]   leave-one-match-out fits (cached)
    python scripts/explore/exp059_dfl_real_labels.py judge           decode, emission, frame AUC / log-loss
    python scripts/explore/exp059_dfl_real_labels.py metrica         DFL-trained (all 7) on Metrica, emission only

Outputs in out/explore/exp059/: lomo_probs_{gid}.npz, judge.csv, emission.csv, metrica_transfer.csv.
Only aggregates are printed (DFL is public, Metrica is public; BAR-ATH only as a visibility mask).
"""
import os
import resource
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import log_loss, roc_auc_score  # noqa: E402

import dfl_lib  # noqa: E402
from common import pm  # noqa: E402
from exp026_v5 import FPS, SEEDS, STEP, barath_inputs, logit, sig  # noqa: E402
from exp057_dfl_judge import OUT as EXP057, decode, donor_masks, load_match, score  # noqa: E402
from metrica_lib import load_game as load_metrica, possession_codes  # noqa: E402

OUT = os.path.join(ROOT, "out", "explore", "exp059")
EXP026 = os.path.join(ROOT, "out", "explore")
GIDS = dfl_lib.MATCHES
VARIANTS = ("v6", "R_ball", "R_free", "R_both", "R_both_blend")
BUCKETS = ("lt2s", "2to5s", "ge5s")
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def fit_gbm(X, y, seed):
    # same settings as exp026_v5.oof (HistGradientBoostingClassifier, max_iter 200, SEEDS)
    return HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(X, y)


def mean_proba(X, Xs_fit, ys_fit, seeds=SEEDS):
    """Average P(away) over the seeds, fitted on (Xs_fit, ys_fit), applied to all rows of X."""
    p = np.zeros(len(X), np.float64)
    for s in seeds:
        clf = fit_gbm(Xs_fit, ys_fit, s)
        p += clf.predict_proba(X)[:, 1]
    return (p / len(seeds)).astype(np.float32)


def train_rows(gid):
    """Subsampled training rows of one match (every STEP-th frame) and the full alive counts."""
    d = load_match(gid)
    n = d["n"]
    alive = d["play"] & np.isin(d["codes"], (0, 1))
    sub = np.zeros(n, bool)
    sub[::STEP] = True
    y = (d["codes"] == 1).astype(np.int8)
    idx_f = np.flatnonzero(alive & sub)
    idx_b = np.flatnonzero(alive & sub & d["native"])
    z = np.load(os.path.join(EXP057, f"feat_{gid}.npz"))
    Xf = z["X_free"][idx_f]
    Xb = z["X_ball"][idx_b]
    out = dict(Xf=Xf, yf=y[idx_f], Xb=Xb, yb=y[idx_b],
               n_alive=int(alive.sum()), n_alive_away=int(np.sum(alive & (d["codes"] == 1))),
               n_native_alive=int(np.sum(alive & d["native"])))
    del z, d
    return out


def stack_blocks(blocks):
    return dict(Xf=np.concatenate([b["Xf"] for b in blocks]), yf=np.concatenate([b["yf"] for b in blocks]),
                Xb=np.concatenate([b["Xb"] for b in blocks]), yb=np.concatenate([b["yb"] for b in blocks]),
                prior=sum(b["n_alive_away"] for b in blocks) / sum(b["n_alive"] for b in blocks))


def names_check():
    """Feature names of the DFL inputs must equal the Metrica ones (exp026_game npz)."""
    ref = np.load(os.path.join(EXP057, f"feat_{GIDS[0]}.npz"))
    return list(ref["names_free"]), list(ref["names_ball"])


# ----------------------------------------------------------------------------- stage fit (LOMO)
def stage_fit(gids):
    os.makedirs(OUT, exist_ok=True)
    for gid in gids:
        path = os.path.join(OUT, f"lomo_probs_{gid}.npz")
        if os.path.exists(path):
            log(f"{gid}: cached, skip")
            continue
        t0 = time.time()
        tr = [o for o in GIDS if o != gid]
        blocks = [train_rows(o) for o in tr]
        S = stack_blocks(blocks)
        del blocks
        z = np.load(os.path.join(EXP057, f"feat_{gid}.npz"))
        Xf_full, Xb_full = z["X_free"], z["X_ball"]
        d = load_match(gid)
        p_free = mean_proba(Xf_full, S["Xf"], S["yf"])
        p_ball = mean_proba(Xb_full, S["Xb"], S["yb"])
        # leakage diagnostics on the held-out alive frames (aggregates only): can "ball present" alone
        # explain P_ball_real? AUC of the native indicator vs AUC of the real emission on native frames.
        alive = d["play"] & np.isin(d["codes"], (0, 1))
        y = d["codes"] == 1
        m_nat = alive & d["native"]
        auc_nat_ind = roc_auc_score(y[alive], d["native"][alive])
        auc_pb = roc_auc_score(y[m_nat], p_ball[m_nat])
        mean_nonnat = float(np.mean(p_ball[alive & ~d["native"]])) if np.any(alive & ~d["native"]) else np.nan
        mean_nat = float(np.mean(p_ball[m_nat]))
        finite_nonnat = float(np.mean(np.isfinite(Xb_full[~d["native"]]).any(1)))
        log(f"{gid}: train free {len(S['yf'])} rows, ball {len(S['yb'])} rows, prior {S['prior']:.3f}; "
            f"AUC(native indicator) {auc_nat_ind:.3f}, AUC(P_ball_real | native) {auc_pb:.3f}; "
            f"mean P_ball_real native {mean_nat:.3f} vs non-native alive {mean_nonnat:.3f}; "
            f"non-native frames with any finite X_ball {finite_nonnat:.1%}")
        np.savez_compressed(path, p_free_real=p_free, p_ball_real=p_ball, prior_train=np.float32(S["prior"]),
                            n_train_free=np.int64(len(S["yf"])), n_train_ball=np.int64(len(S["yb"])))
        del S, Xf_full, Xb_full, d, z, p_free, p_ball
        log(f"{gid}: fits done in {time.time() - t0:.0f}s, peak RSS {peak_rss():.0f} MB")


# ----------------------------------------------------------------------------- stage judge
def variant_inputs(d, pfr, pbr, prior_tr):
    """Per variant: (ball emission, free emission, prior for the logit combination and decoder)."""
    lb6 = 0.5 * logit(d["p_base"]) + 0.5 * logit(d["p_mid"])
    lf_cur = logit(d["p_free"])
    lpf, lpb = logit(pfr), logit(pbr)
    lp = logit(prior_tr)
    return {
        "v6": (sig(lb6 + lf_cur - logit(d["prior"])), d["p_free"], d["prior"]),
        "R_ball": (sig(lpb + lf_cur - lp), d["p_free"], prior_tr),
        "R_free": (sig(lb6 + lpf - lp), pfr, prior_tr),
        "R_both": (sig(lpb + lpf - lp), pfr, prior_tr),
        "R_both_blend": (sig(0.5 * lpb + 0.5 * lb6 + lpf - lp), pfr, prior_tr),
    }


def spell_buckets(gt, n):
    """Bucket per frame of the provider possession spells (0 < 2 s, 1 2-5 s, 2 >= 5 s), -1 elsewhere."""
    runs = pm.valid_runs(gt)
    bucket = np.full(n, -1, np.int8)
    for a, b, _ in pm.possession_spells(gt, runs):
        dur = b - a
        bucket[a:b] = 0 if dur < 2 * FPS else (1 if dur < 5 * FPS else 2)
    return bucket


def stage_judge():
    os.makedirs(OUT, exist_ok=True)
    bv, _ = barath_inputs()
    bv = np.asarray(bv, bool)
    rows, emis, auc_rows = [], [], []
    emis_acc = {}  # (variant, bucket, visible) -> [sum_pc, n]
    for gid in GIDS:
        t0 = time.time()
        d = load_match(gid)
        z = np.load(os.path.join(OUT, f"lomo_probs_{gid}.npz"))
        pfr, pbr, prior_tr = z["p_free_real"], z["p_ball_real"], float(z["prior_train"])
        masks = donor_masks(d["play"], bv)
        vi = variant_inputs(d, pfr, pbr, prior_tr)
        bucket = spell_buckets(d["gt"], d["n"])
        frames = (bucket >= 0) & (d["gt"] < 2)
        y_alive = d["codes"] == 1
        # frame-level quality on the held-out alive frames
        alive = d["play"] & np.isin(d["codes"], (0, 1))
        m_nat = alive & d["native"]
        for name, p, m in (("P_ball_base", d["p_base"], m_nat), ("P_ball_real", pbr, m_nat),
                           ("P_free_cur", d["p_free"], alive), ("P_free_real", pfr, alive)):
            pp = np.clip(p[m].astype(np.float64), 1e-6, 1 - 1e-6)
            auc_rows.append(dict(gid=gid, kind="auc_logloss", variant=name, bucket="-", visibility="-",
                                 value=roc_auc_score(y_alive[m], p[m]), frames=int(m.sum())))
            auc_rows.append(dict(gid=gid, kind="auc_logloss_ll", variant=name, bucket="-", visibility="-",
                                 value=log_loss(y_alive[m], pp), frames=int(m.sum())))
        for vname in VARIANTS:
            pv, pf, prior_v = vi[vname]
            dd = dict(d, prior=prior_v)
            for mname, vis in masks.items():
                visible = vis & d["native"]
                pt = np.where(visible, pv, pf)
                # emission inside provider possession spells (before decoding)
                pc = np.where(d["gt"] == 1, pt, 1 - pt)
                for k in range(3):
                    for vflag, vlab in ((True, "visible"), (False, "hidden")):
                        sel = frames & (bucket == k) & (visible == vflag)
                        s = emis_acc.setdefault((vname, k, vlab), [0.0, 0])
                        s[0] += float(np.sum(pc[sel]))
                        s[1] += int(sel.sum())
                pred = decode(pt, d["pdead"]["w8"], dd, vis, d["ball_out"])
                rows.append(dict(gid=gid, variant=vname, mask=mname, **score(d, pred, vis)))
        log(f"{gid}: judged in {time.time() - t0:.0f}s (train prior {prior_tr:.3f}, v6 pseudo prior {d['prior']:.3f}), "
            f"peak RSS {peak_rss():.0f} MB")
        del d, z, vi, pfr, pbr
    # donor mean per (gid, variant) and the report
    df = pd.DataFrame(rows)
    cols = [c for c in df.columns if c not in ("gid", "variant", "mask")]
    dm = df.groupby(["gid", "variant"], as_index=False)[cols].mean()
    dm["mask"] = "donor_mean"
    pd.concat([df, dm], ignore_index=True).to_csv(os.path.join(OUT, "judge.csv"), index=False)
    for (vname, k, vlab), (s, nfr) in emis_acc.items():
        emis.append(dict(gid="all", kind="pc", variant=vname, bucket=BUCKETS[k], visibility=vlab,
                         value=s / max(nfr, 1), frames=nfr))
    pd.DataFrame(emis + auc_rows).to_csv(os.path.join(OUT, "emission.csv"), index=False)
    report_judge(dm, pd.DataFrame(emis), pd.DataFrame(auc_rows))
    log(f"judge done, peak RSS {peak_rss():.0f} MB")


def report_judge(dm, emis, auc):
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    cols = ["sf1", "mf1", "poss_pm", "pctD", "ep_f1", "rec_lt2", "rec_2to5", "rec_ge5"]
    summ = dm.groupby("variant")[cols].mean().reindex(list(VARIANTS))
    print("\n--- mean over 7 matches (donor mean, ball_out on) ---", flush=True)
    print(summ.round(4).to_string(), flush=True)
    sf = dm.pivot(index="gid", columns="variant", values="sf1")[list(VARIANTS)]
    print("\n--- spellF1 per match (donor mean) ---", flush=True)
    print(sf.round(4).to_string(), flush=True)
    print("\n--- dSF1 vs v6 per match ---", flush=True)
    dlt = sf.drop(columns="v6").sub(sf["v6"], axis=0)
    print(dlt.round(4).to_string(), flush=True)
    for v in dlt.columns:
        print(f"  {v:<13} mean dSF1 {dlt[v].mean():+.4f}  W/L {int((dlt[v] > 1e-9).sum())}/{int((dlt[v] < -1e-9).sum())}"
              f"  dMF1 {(dm[dm.variant == v].set_index('gid')['mf1'] - dm[dm.variant == 'v6'].set_index('gid')['mf1']).mean():+.4f}",
              flush=True)
    print("\n--- emission: mean P(correct team) in provider spells (frame-pooled, 7 matches x 4 masks) ---", flush=True)
    pt = emis.pivot_table(index="variant", columns=["visibility", "bucket"], values="value")
    pt = pt.reindex(list(VARIANTS))
    print(pt.round(3).to_string(), flush=True)
    print("frames:", emis.groupby(["visibility", "bucket"])["frames"].first().to_dict(), flush=True)
    print("\n--- frame-level AUC / log-loss on held-out alive frames (pooled over matches, mean) ---", flush=True)
    au = auc[auc["kind"] == "auc_logloss"].groupby("variant")["value"].mean()
    ll = auc[auc["kind"] == "auc_logloss_ll"].groupby("variant")["value"].mean()
    print(pd.DataFrame(dict(AUC=au, logloss=ll)).round(4).to_string(), flush=True)


# ----------------------------------------------------------------------------- stage metrica
def stage_metrica():
    os.makedirs(OUT, exist_ok=True)
    names_f, names_b = names_check()
    blocks = [train_rows(o) for o in GIDS]
    S = stack_blocks(blocks)
    del blocks
    log(f"all-7 training: free {len(S['yf'])} rows, ball {len(S['yb'])} rows, prior {S['prior']:.3f}")
    rows = []
    for g in (1, 2, 3):
        z = np.load(os.path.join(EXP026, f"exp026_game{g}.npz"))
        nf, nb = [str(x) for x in z["names_free"]], [str(x) for x in z["names_ball"]]
        same_f, same_b = nf == [str(x) for x in names_f], nb == [str(x) for x in names_b]
        log(f"metrica {g}: names equal free {same_f} ({len(nf)}), ball {same_b} ({len(nb)})")
        if not (same_f and same_b):
            raise ValueError("feature names differ from the DFL inputs")
        periods = [tuple(map(int, p)) for p in z["periods"]]
        Xf, Xb = z["X_free"], z["X_ball"]
        mg = load_metrica(g)
        n = len(mg.period)
        play = np.zeros(n, bool)
        for a, b in periods:
            play[a:b] = True
        gt = possession_codes(mg)
        gt[~play] = 3
        native = np.isfinite(mg.ball[:, 0])
        del mg
        pz = np.load(os.path.join(EXP026, f"exp026_probs_game{g}.npz"))
        pf_dfl = mean_proba(Xf, S["Xf"], S["yf"])
        pb_dfl = mean_proba(Xb, S["Xb"], S["yb"])
        alive = play & (gt < 2)
        m_b = alive & native
        y = gt == 1
        for name, p, m in (("P_free_DFL", pf_dfl, alive), ("P_free_pseudo", pz["p_free"], alive),
                           ("P_ball_DFL", pb_dfl, m_b), ("P_ball_pseudo", pz["p_ball"], m_b)):
            pp = np.clip(p[m].astype(np.float64), 1e-6, 1 - 1e-6)
            rows.append(dict(game=g, model=name, frames=int(m.sum()), auc=roc_auc_score(y[m], p[m]),
                             acc=float(np.mean((p[m] > 0.5) == y[m])), logloss=log_loss(y[m], pp)))
        del Xf, Xb, pz, pf_dfl, pb_dfl, gt, native, play
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "metrica_transfer.csv"), index=False)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False), flush=True)
    print("mean over games:", df.groupby("model")[["auc", "acc", "logloss"]].mean().round(4).to_string(), flush=True)
    log(f"metrica done, peak RSS {peak_rss():.0f} MB")


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    cmd, rest = argv[0], argv[1:]
    if cmd == "fit":
        stage_fit(rest or GIDS)
    elif cmd == "judge":
        stage_judge()
    elif cmd == "metrica":
        stage_metrica()
    else:
        raise SystemExit(f"unknown stage {cmd}")


if __name__ == "__main__":
    main(sys.argv[1:])
