"""exp-053: where are the short GT possessions (< 5 s) lost? Teacher / emission / decoder, on Metrica.

Bench of exp-042 / exp-052 (rv03_metrica_official_gt): official-style GT `cross` (chosen by the exp-042
rule) and `mid` (robustness), native and aligned (mode b) ball masks, cached exp-026 `base`
probabilities, the v4 decoder (exp026_v5.decode = make_submission joint H/A/D Viterbi, temperature 0.85,
D_PARAMS, poss_per_min 3). No retraining.

Stage `spells` (one row per GT spell x GT x mask):
  type     what is on each side of the spell: O|O (other team on both sides: interception / rebound
           between two rival spells), D|O (a stoppage on one side, the other team on the other), D|D
           (stoppage on both sides, e.g. a restart lost at once), edge (period edge on a side). Flag
           same_via_D: on a D side, the spell beyond the D is the same team (A-D-A).
  v4_hit   matched at IoU 0.5 by the v4 prediction (greedy official matching on the filled prediction).
  teacher  featlib.timed_team_labels `base` and `mid` (control >= 12 frames at < 1.5 m), built with the
           native ball (what trained the cached models) and with the mask; used as the prediction, with
           the GT D painted on top (+D) or not (raw). Recall at IoU 0.5.
  emission inside the spell: mean P(correct team) of the decoded emission (P_vis = ball+free on visible
           frames, P_free in gaps), split by source, share of frames with P(correct) > 0.5, team evidence
           temp * sum(logit P(correct) - logit prior(correct)) (nats, clipped as hmm3), mean p_dead.
  oracle   hit with the oracle emission at the v4 parameters (soft GT team 0.8, soft GT dead 0.9).
Stage `teacher`: teacher definition sweep (switch timing base / mid x control frames 12 / 6 / 3 x
  distance 1.0 / 1.5 / 2.0 m), native ball, GT D on top: short-spell recall and teacher precision.
Stage `diag`: for the short spells the emission flags but v4 misses, what v4 predicts there.
Stage `oracle` (mask-free; GT team / dead emission): soft levels, half oracles, and a sweep of
  poss_per_min x temperature (+ min_dead_s) with the full oracle: spellF1, rate, short-spell recall.
Stage `real`: the same kind of relaxation with the real emission (native + 4 aligned masks), scored per
  match and per paired 5-min block (RV protocol, ideas/revalidation-test-plan.md).
Metrica is public; BAR-ATH enters only as a visibility pattern.
    OMP_NUM_THREADS=4 uv run python scripts/explore/exp053_short_spells.py [--stage spells|teacher|diag|oracle|real] [--report]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import featlib
from common import pm
from deadlib import extend_only
from exp026_v5 import FPS, GIDS, TEMP, barath_inputs, dead_probs, decode, logit, sig
from hmm3 import CLIP, viterbi3
from metrica_lib import PITCH, load_game
from rvlib import spell_f1
import make_submission as ms
import rv03_metrica_official_gt as rv03

OUT = os.path.join(featlib.OUT, "exp053")
os.makedirs(OUT, exist_ok=True)
GT_KEYS = ("cross", "mid")
SHORT_S = 5.0
DUR_BINS = (0, 2, 5, 10, 30, np.inf)
DUR_NAMES = ("<2s", "2-5s", "5-10s", "10-30s", ">30s")
TYPES = ("O|O", "D|O", "D|D", "edge")
V4 = dict(temp=TEMP, ppm=ms.POSS_PER_MIN, min_dead_s=ms.D_PARAMS["min_dead_s"], stops=ms.D_PARAMS["stops_per_min"])
Q_TEAM, Q_DEAD = 0.8, 0.9


def cfg(**kw):
    return dict(V4, **kw)


# oracle grid (fixed before running): soft levels and half oracles at the v4 parameters, then a sweep
ORACLE_CFGS = {"OT.65+OD": (0.65, 0.9, V4), "OT.8+OD": (0.8, 0.9, V4), "OT.9+OD": (0.9, 0.9, V4),
               "OT.8+realD": (0.8, None, V4), "realT+OD": (None, 0.9, V4)}
for _ppm in (3, 6, 12, 24, 48):
    for _t in (0.4, 0.85, 1.5, 3.0):
        ORACLE_CFGS[f"OT.8+OD ppm{_ppm} T{_t}"] = (0.8, 0.9, cfg(ppm=_ppm, temp=_t))
for _ppm in (3, 12):
    ORACLE_CFGS[f"OT.8+OD ppm{_ppm} T0.85 md1"] = (0.8, 0.9, cfg(ppm=_ppm, min_dead_s=1.0))
REAL_CFGS = {"v4": V4, "ppm6": cfg(ppm=6), "ppm12": cfg(ppm=12), "ppm24": cfg(ppm=24),
             "T0.4": cfg(temp=0.4), "T1.5": cfg(temp=1.5), "T3.0": cfg(temp=3.0),
             "ppm12 T1.5": cfg(ppm=12, temp=1.5), "ppm12 T3.0": cfg(ppm=12, temp=3.0),
             "ppm24 T3.0": cfg(ppm=24, temp=3.0), "md2": cfg(min_dead_s=2.0),
             "ppm12 T1.5 md2": cfg(ppm=12, temp=1.5, min_dead_s=2.0)}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# ----------------------------------------------------------------------------- pieces
def decode_cfg(p_team, p_dead, prior, periods, vis, ball_out, temp, ppm, min_dead_s, stops):
    """exp026_v5.decode with the decoder parameters exposed."""
    out = vis & ball_out
    s_ = pd.Series(out)
    out &= s_.groupby(s_.ne(s_.shift()).cumsum()).transform("size").values >= FPS // 2
    pred = np.full(len(vis), 3, np.int8)
    kw = dict(ms.D_PARAMS, temp_t=temp, poss_per_min=ppm, min_dead_s=min_dead_s, stops_per_min=stops)
    for a, b in periods:
        first = viterbi3(p_team[a:b], p_dead[a:b], prior, ms.PRIOR_D, **kw)
        force = extend_only(out[a:b], first == 2, 5 * FPS)
        pred[a:b] = viterbi3(p_team[a:b], p_dead[a:b], prior, ms.PRIOR_D, force_dead=force, **kw)
    return pred


def spell_typology(gt, runs):
    """[(a, b, k, type, detail, same_via_D)] for the GT possession spells (same order as possession_spells)."""
    segs = pm.segments(gt, runs)
    out = []
    for j, (a, b, k) in enumerate(segs):
        if k > 1:
            continue

        def side(step):
            jj = j + step
            if not 0 <= jj < len(segs) or (segs[jj][1] != a if step < 0 else segs[jj][0] != b):
                return "E", ""
            c = segs[jj][2]
            if c < 2:
                return "O", ""
            j2 = jj + step
            ok = 0 <= j2 < len(segs) and (segs[j2][1] == segs[jj][0] if step < 0 else segs[j2][0] == segs[jj][1])
            beyond = segs[j2][2] if ok else -1
            return "D", "S" if beyond == k else "O" if beyond in (0, 1) else "E"

        (l, lb), (r, rb) = side(-1), side(1)
        if "E" in (l, r):
            t = "edge"
        elif l == r:
            t = f"{l}|{r}"
        else:
            t = "D|O"
        detail = "|".join(sorted([l + (f"({lb})" if lb else ""), r + (f"({rb})" if rb else "")]))
        out.append((a, b, k, t, detail, "S" in (lb, rb)))
    return out


def hits(gs, pred, runs, thr=0.5):
    """GT spells matched at IoU thr (official greedy matching on the filled prediction), and n_pred."""
    filled = pm.fill_abstentions(pred.copy(), runs)
    ps = pm.possession_spells(filled, runs)
    return pm.matched_gt_flags(pm.spell_overlaps(gs, ps), len(gs), thr), len(ps)


def teacher_pred(team, gt, with_d):
    p = np.where(team >= 0, team, 3).astype(np.int8)
    if with_d:
        p = np.where(gt == 2, 2, p).astype(np.int8)
    p[gt == 3] = 3
    return p


def oracle_inputs(gt, q_team, q_dead, p_team_real, p_dead_real):
    pt = p_team_real if q_team is None else np.where(gt == 1, q_team, np.where(gt == 0, 1 - q_team, np.nan))
    pdd = p_dead_real if q_dead is None else np.where(gt == 2, q_dead, 1 - q_dead)
    return pt, pdd


def evidence(pc, prior_c, temp):
    pc = np.clip(pc, CLIP, 1 - CLIP)
    return temp * np.sum(np.log(pc / (1 - pc)) - np.log(prior_c / (1 - prior_c)))


def game_inputs(gid, bar_bv, p_dead):
    g = load_game(gid)
    z = np.load(os.path.join(featlib.OUT, f"exp026_game{gid}.npz"))
    periods = [tuple(map(int, p)) for p in z["periods"]]
    dmin, near_team = z["dmin"], z["near_team"]
    n = len(g.period)
    play = np.zeros(n, bool)
    for a, b in periods:
        play[a:b] = True
    gts = rv03.official_style_gts(g)[0]
    gts = {k: np.where(play, gts[k], 3).astype(np.int8) for k in GT_KEYS}
    native = np.isfinite(g.ball[:, 0])
    L, W = PITCH
    bx, by = g.ball[:, 0], g.ball[:, 1]
    with np.errstate(invalid="ignore"):
        ball_out = (bx < -ms.OUT_MARGIN) | (bx > L + ms.OUT_MARGIN) | (by < -ms.OUT_MARGIN) | (by > W + ms.OUT_MARGIN)
    masks = {"native": native, **rv03.aligned_masks(g, native, periods, bar_bv)}
    teach = {mode: featlib.timed_team_labels(dmin, near_team, native, periods, mode) for mode in ("base", "mid")}
    prior = float(np.mean(teach["base"][play & native & (teach["base"] >= 0)] == 1))
    c = np.load(os.path.join(featlib.OUT, f"exp026_probs_game{gid}.npz"))
    p_free, p_ball = c["p_free"].astype(np.float64), c["p_ball"].astype(np.float64)
    pv = sig(logit(p_ball) + logit(p_free) - logit(prior))
    del g, z, c
    return dict(periods=periods, play=play, gts=gts, masks=masks, ball_out=ball_out, teach=teach, prior=prior,
                p_free=p_free, pv=pv, p_dead=p_dead[gid].astype(np.float64), dmin=dmin, near_team=near_team,
                minutes=play.sum() / FPS / 60)


def short_summary(gs, flags, types):
    dur = np.array([(b - a) / FPS for a, b, _ in gs])
    out = {"R<2s": flags[dur < 2].mean(), "R2-5s": flags[(dur >= 2) & (dur < 5)].mean(),
           "R<5s": flags[dur < 5].mean(), "R>=5s": flags[dur >= 5].mean()}
    for t in TYPES:
        m = (dur < 5) & (types == t)
        out[f"R<5s {t}"] = flags[m].mean() if m.any() else np.nan
    return out


# ----------------------------------------------------------------------------- stages
def stage_spells(bar_bv, p_dead):
    rows = []
    for gid in GIDS:
        G = game_inputs(gid, bar_bv, p_dead)
        periods, prior = G["periods"], G["prior"]
        for gk, gt in G["gts"].items():
            runs = pm.valid_runs(gt)
            typ = spell_typology(gt, runs)
            gs = [(a, b, k) for a, b, k, *_ in typ]
            assert gs == pm.possession_spells(gt, runs)
            t_hits = {}
            for mode in ("base", "mid"):
                t_hits[f"t_{mode}_D"] = hits(gs, teacher_pred(G["teach"][mode], gt, True), runs)[0]
            t_hits["t_base_raw"] = hits(gs, teacher_pred(G["teach"]["base"], gt, False), runs)[0]
            for mode in ("base", "mid"):
                t_hits[f"t_{mode}_D_iou3"] = hits(gs, teacher_pred(G["teach"][mode], gt, True), runs, 0.3)[0]
            t_frac = {f"t_{mode}_frac": teacher_pred(G["teach"][mode], gt, True) for mode in ("base", "mid")}
            pt, pdd = oracle_inputs(gt, Q_TEAM, Q_DEAD, None, None)
            orc = hits(gs, decode_cfg(pt, pdd, prior, periods, G["masks"]["native"], G["ball_out"], **V4), runs)[0]
            for mk, vis in G["masks"].items():
                p_team = np.where(vis, G["pv"], G["p_free"])
                raw = decode(p_team, G["p_dead"], prior, periods, vis, G["ball_out"])
                if gk == GT_KEYS[0] and mk == "native":
                    assert np.array_equal(raw, decode_cfg(p_team, G["p_dead"], prior, periods, vis, G["ball_out"], **V4))
                v4h = hits(gs, raw, runs)[0]
                tm = {mode: featlib.timed_team_labels(G["dmin"], G["near_team"], vis, periods, mode) for mode in ("base", "mid")}
                tmh = {f"tm_{mode}_D": hits(gs, teacher_pred(tm[mode], gt, True), runs)[0] for mode in tm}
                for i, (a, b, k, t, det, svd) in enumerate(typ):
                    pc = p_team[a:b] if k == 1 else 1 - p_team[a:b]
                    v = vis[a:b]
                    pvc = G["pv"][a:b] if k == 1 else 1 - G["pv"][a:b]
                    pfc = G["p_free"][a:b] if k == 1 else 1 - G["p_free"][a:b]
                    prior_c = prior if k == 1 else 1 - prior
                    rows.append(dict(game=gid, gtk=gk, mask=mk, cond=mk.split()[0], i=i, a=a, b=b, k=k, dur=(b - a) / FPS,
                                     type=t, detail=det, same_via_D=svd, vis=v.mean(), v4_hit=bool(v4h[i]),
                                     oracle_hit=bool(orc[i]),
                                     **{key: bool(h[i]) for key, h in {**t_hits, **tmh}.items()},
                                     **{key: np.mean(tp[a:b] == k) for key, tp in t_frac.items()},
                                     pc=pc.mean(), pc_vis=pvc[v].mean() if v.any() else np.nan,
                                     pc_free_gap=pfc[~v].mean() if (~v).any() else np.nan, pc_free_all=pfc.mean(),
                                     frac_pc=np.mean(pc > 0.5), ev=evidence(pc, prior_c, TEMP),
                                     pdead=G["p_dead"][a:b].mean()))
            log(f"game {gid} GT {gk}: {len(gs)} spells")
        del G
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "spells.csv"), index=False)
    return df


TEACHER_GRID = [(mode, fr, dist) for mode in ("base", "mid") for fr in (12, 6, 3) for dist in (1.0, 1.5, 2.0)]


def stage_teacher(bar_bv, p_dead):
    """Teacher definition sweep (control frames x distance x switch timing), native ball, GT D on top:
    can a teacher contain the short spells, and at what precision cost? No model involved."""
    rows = []
    fr0, d0 = featlib.CTRL_FRAMES, featlib.CTRL_DIST
    for gid in GIDS:
        G = game_inputs(gid, bar_bv, p_dead)
        nat = G["masks"]["native"]
        for mode, fr, dist in TEACHER_GRID:
            featlib.CTRL_FRAMES, featlib.CTRL_DIST = fr, dist
            team = featlib.timed_team_labels(G["dmin"], G["near_team"], nat, G["periods"], mode)
            for gk, gt in G["gts"].items():
                runs = pm.valid_runs(gt)
                typ = spell_typology(gt, runs)
                gs = [(a, b, k) for a, b, k, *_ in typ]
                types = np.array([t for *_, t, _, _ in typ])
                pred = teacher_pred(team, gt, True)
                fl, npred = hits(gs, pred, runs)
                alive = (gt < 2) & (team >= 0)
                rows.append(dict(game=gid, gtk=gk, mode=mode, frames=fr, dist=dist, spellF1=spell_f1(gt, pred),
                                 P05=fl.sum() / npred, pred_pm=npred / G["minutes"], frame_acc=np.mean(team[alive] == gt[alive]),
                                 **short_summary(gs, fl, types)))
        featlib.CTRL_FRAMES, featlib.CTRL_DIST = fr0, d0
        log(f"teacher game {gid}")
        del G
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "teacher.csv"), index=False)
    return df


def stage_diag(bar_bv, p_dead):
    """Short GT spells that the emission flags but v4 misses (GT cross): what the v4 prediction does there."""
    sp = rd("spells")
    rows = []
    for gid in GIDS:
        G = game_inputs(gid, bar_bv, p_dead)
        gt = G["gts"]["cross"]
        runs = pm.valid_runs(gt)
        for mk, vis in G["masks"].items():
            pt = np.where(vis, G["pv"], G["p_free"])
            f = pm.fill_abstentions(decode(pt, G["p_dead"], G["prior"], G["periods"], vis, G["ball_out"]), runs)
            ps = pm.possession_spells(f, runs)
            x = sp[(sp.game == gid) & (sp.gtk == "cross") & (sp["mask"] == mk) & (sp.dur < SHORT_S)]
            x = x[(x.pc > 0.5) & (x.pdead < 0.5) & ~x.v4_hit]
            for r in x.itertuples():
                ov = [((min(b, r.b) - max(a, r.a)) / (max(b, r.b) - min(a, r.a)), (b - a) / FPS)
                      for a, b, k in ps if k == r.k and b > r.a and a < r.b]
                iou, plen = max(ov, default=(0.0, 0.0))
                seg = f[r.a:r.b]
                own, dead = np.mean(seg == r.k), np.mean(seg == 2)
                why = ("IoU 0.3-0.5 (borders)" if iou >= 0.3 else "merged in longer same-team pred" if own >= 0.5 and plen > r.dur
                       else "inside pred D" if dead >= 0.5 else "other team / no spell")
                rows.append(dict(game=gid, mask=mk, cond=mk.split()[0], type=r.type, dur=r.dur, own=own, iou=iou,
                                 pred_len=plen, ev=r.ev, why=why))
        del G
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "diag.csv"), index=False)
    return df


def report_diag(dg):
    print("\n=== 5b. short GT spells (cross) flagged by the emission but missed by v4: what v4 predicts there ===")
    for cond, q in dg.groupby("cond"):
        print(f"-- {cond}: n/mask {len(q) / q['mask'].nunique():.0f}; median evidence {q.ev.median():.0f} nats, own-team share "
              f"{q.own.median():.2f}, best IoU {q.iou.median():.2f}, pred spell {q.pred_len.median():.1f} s vs GT {q.dur.median():.1f} s; "
              + ", ".join(f"{k} {v:.1%}" for k, v in q.why.value_counts(normalize=True).items()))


def stage_oracle(bar_bv, p_dead):
    rows = []
    for gid in GIDS:
        G = game_inputs(gid, bar_bv, p_dead)
        nat = G["masks"]["native"]
        p_team_nat = np.where(nat, G["pv"], G["p_free"])
        for gk, gt in G["gts"].items():
            runs = pm.valid_runs(gt)
            typ = spell_typology(gt, runs)
            gs = [(a, b, k) for a, b, k, *_ in typ]
            types = np.array([t for *_, t, _, _ in typ])
            for name, (qt, qd, c) in ORACLE_CFGS.items():
                pt, pdd = oracle_inputs(gt, qt, qd, p_team_nat, G["p_dead"])
                pred = decode_cfg(pt, pdd, G["prior"], G["periods"], nat, G["ball_out"], **c)
                fl, npred = hits(gs, pred, runs)
                rows.append(dict(game=gid, gtk=gk, config=name, spellF1=spell_f1(gt, pred), pred_pm=npred / G["minutes"],
                                 gt_pm=len(gs) / G["minutes"], d_share=np.mean(pred[G["play"]] == 2),
                                 **short_summary(gs, fl, types)))
            log(f"oracle game {gid} GT {gk}: " + "  ".join(f"{r['config']} {r['spellF1']:.3f}" for r in rows[-5:]))
        del G
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "oracle.csv"), index=False)
    return df


def stage_real(bar_bv, p_dead):
    rows, blocks = [], []
    for gid in GIDS:
        G = game_inputs(gid, bar_bv, p_dead)
        typs = {}
        for gk, gt in G["gts"].items():
            runs = pm.valid_runs(gt)
            typ = spell_typology(gt, runs)
            typs[gk] = (runs, [(a, b, k) for a, b, k, *_ in typ], np.array([t for *_, t, _, _ in typ]))
        for mk, vis in G["masks"].items():
            p_team = np.where(vis, G["pv"], G["p_free"])
            for name, c in REAL_CFGS.items():
                pred = decode_cfg(p_team, G["p_dead"], G["prior"], G["periods"], vis, G["ball_out"], **c)
                for gk, gt in G["gts"].items():
                    runs, gs, types = typs[gk]
                    fl, npred = hits(gs, pred, runs)
                    rows.append(dict(game=gid, gtk=gk, mask=mk, cond=mk.split()[0], config=name,
                                     spellF1=spell_f1(gt, pred), pred_pm=npred / G["minutes"],
                                     d_share=np.mean(pred[G["play"]] == 2), **short_summary(gs, fl, types)))
                    blocks += [dict(game=gid, gtk=gk, mask=mk, cond=mk.split()[0], config=name, block=b, spellF1=s)
                               for b, s in rv03.block_scores(gt, pred, G["periods"])]
            log(f"real game {gid} {mk}: " + "  ".join(f"{r['config']} {r['spellF1']:.3f}" for r in rows
                                                       if r["game"] == gid and r["mask"] == mk and r["gtk"] == "cross"))
        del G
    df, bk = pd.DataFrame(rows), pd.DataFrame(blocks)
    df.to_csv(os.path.join(OUT, "real.csv"), index=False)
    bk.to_csv(os.path.join(OUT, "real_blocks.csv"), index=False)
    return df, bk


# ----------------------------------------------------------------------------- report
def pooled_by_mask(df, cond):
    """Rows of one condition; every mask counts once per spell (shares are means over masks)."""
    return df[df.cond == cond]


def report_spells(sp):
    print("\n=== 1. typology of the GT spells < 5 s (pooled over matches; mean over masks of a condition) ===")
    for gk in GT_KEYS:
        nat = sp[(sp.gtk == gk) & (sp.cond == "native")]
        al = sp[(sp.gtk == gk) & (sp.cond == "aligned")]
        ns, als = nat[nat.dur < SHORT_S], al[al.dur < SHORT_S]
        print(f"\n-- GT {gk}: {len(nat)} spells, {len(ns)} < 5 s ({len(ns) / len(nat):.1%}); "
              f"v4 recall@0.5 short native {ns.v4_hit.mean():.3f} aligned {als.v4_hit.mean():.3f}; "
              f">= 5 s native {nat[nat.dur >= SHORT_S].v4_hit.mean():.3f} aligned {al[al.dur >= SHORT_S].v4_hit.mean():.3f}")
        rows = []
        for t in TYPES:
            a, x = ns[ns.type == t], als[als.type == t]
            rows.append(dict(type=t, share=len(a) / len(ns), n=len(a), med_s=a.dur.median(), lt2s=np.mean(a.dur < 2),
                             same_via_D=a.same_via_D.mean(), v4_native=a.v4_hit.mean(), v4_aligned=x.v4_hit.mean(),
                             vis_full_al=np.mean(x.vis == 1), vis_part_al=np.mean((x.vis > 0) & (x.vis < 1)),
                             vis_none_al=np.mean(x.vis == 0), vis_full_nat=np.mean(a.vis == 1),
                             v4_al_visfull=x[x.vis == 1].v4_hit.mean()))
        print(pd.DataFrame(rows).set_index("type").round(3).to_string())
        print("   detail (native): " + ", ".join(f"{k} {v:.1%}" for k, v in ns.detail.value_counts(normalize=True).items()))
        d = ns[ns.type == "D|D"]
        if len(d):
            print(f"   D|D: same team beyond both D {np.mean(d.detail == 'D(S)|D(S)'):.1%}, beyond one {np.mean(d.same_via_D & (d.detail != 'D(S)|D(S)')):.1%}")
        print("   v4 recall (aligned) by same_via_D: " + ", ".join(
            f"{k}: {q.v4_hit.mean():.3f} (n={len(q) // 4})" for k, q in als.groupby("same_via_D")))

    print("\n=== 2. teacher used as the prediction: recall@0.5 of the GT spells (+D = GT D painted on top) ===")
    cols = ("t_base_D", "t_mid_D", "t_base_raw", "tm_base_D", "tm_mid_D")
    for gk in GT_KEYS:
        for cond in ("native", "aligned"):
            x = sp[(sp.gtk == gk) & (sp.cond == cond)]
            rows = []
            for lab, q in [("<2s", x[x.dur < 2]), ("2-5s", x[(x.dur >= 2) & (x.dur < 5)]), ("<5s", x[x.dur < 5])] + \
                    [(f"<5s {t}", x[(x.dur < 5) & (x.type == t)]) for t in TYPES] + [(">=5s", x[x.dur >= 5])]:
                rows.append(dict(group=lab, **{c: q[c].mean() for c in cols}, v4=q.v4_hit.mean(), oracle=q.oracle_hit.mean()))
            print(f"\n-- GT {gk}, {cond} (t_* = teacher from the native ball; tm_* = teacher from the mask's ball)")
            print(pd.DataFrame(rows).set_index("group").round(3).to_string())

    print("\n=== 3. emission inside the GT spells (mean over spells; P(correct team) of the decoded emission) ===")
    for gk in GT_KEYS:
        for cond in ("native", "aligned"):
            x = sp[(sp.gtk == gk) & (sp.cond == cond)].copy()
            x["dbin"] = pd.cut(x.dur, DUR_BINS, right=False, labels=DUR_NAMES)
            x["flag"] = (x.pc > 0.5) & (x.pdead < 0.5)
            agg = dict(n=("pc", "size"), pc=("pc", "mean"), pc_vis=("pc_vis", "mean"), pc_free_gap=("pc_free_gap", "mean"),
                       pc_free_all=("pc_free_all", "mean"), frac_pc=("frac_pc", "mean"), flag=("flag", "mean"),
                       ev_med=("ev", "median"), pdead=("pdead", "mean"), v4=("v4_hit", "mean"))
            t1 = x.groupby("dbin", observed=True).agg(**agg)
            s = x[x.dur < SHORT_S]
            t2 = s.groupby("type").agg(**agg).reindex(TYPES)
            t2.index = [f"<5s {t}" for t in t2.index]
            t = pd.concat([t1, t2])
            t["n"] = t.n / x["mask"].nunique()
            print(f"\n-- GT {gk}, {cond}")
            print(t.round(3).to_string())
            print(f"   v4 recall of short spells the emission flags: {s[s.flag].v4_hit.mean():.3f} (n={s.flag.sum() / x['mask'].nunique():.0f}); "
                  f"not flagged: {s[~s.flag].v4_hit.mean():.3f}")

    print("\n=== 5. cascade for the short spells v4 misses (order: decoder kills it even with the oracle emission ->"
          " teacher(+D, native) misses it -> emission does not flag it -> decoder with the real emission) ===")
    for gk in GT_KEYS:
        for cond in ("native", "aligned"):
            x = sp[(sp.gtk == gk) & (sp.cond == cond) & (sp.dur < SHORT_S)].copy()
            x["flag"] = (x.pc > 0.5) & (x.pdead < 0.5)
            miss = x[~x.v4_hit]
            cause = np.select([~miss.oracle_hit, ~miss.t_base_D, ~miss.flag],
                              ["decoder (structural)", "teacher", "emission"], "decoder (real emission)")
            miss = miss.assign(cause=cause)
            tab = pd.crosstab(miss.type, miss.cause, normalize="index").reindex(TYPES)
            tab["share_of_missed"] = miss.type.value_counts(normalize=True).reindex(TYPES)
            print(f"\n-- GT {gk}, {cond}: missed {len(miss) / x['mask'].nunique():.0f} of {len(x) / x['mask'].nunique():.0f}; overall: "
                  + ", ".join(f"{k} {v:.1%}" for k, v in miss.cause.value_counts(normalize=True).items()))
            print(tab.round(3).to_string())
            mg = dict(oracle_miss=(~miss.oracle_hit).mean(), teacher_miss=(~miss.t_base_D).mean(),
                      teacher_mid_miss=(~miss.t_mid_D).mean(), emission_noflag=(~miss.flag).mean(),
                      teacher_miss_iou3=(~miss.t_base_D_iou3).mean(), teacher_majority_wrong=(miss.t_base_frac < 0.5).mean(),
                      teacher_no_frame=(miss.t_base_frac == 0).mean())
            print("   marginals over the missed: " + ", ".join(f"{k} {v:.1%}" for k, v in mg.items()))
            ct = miss.assign(teacher=np.where(miss.t_base_D, "T hit", "T miss"), emission=np.where(miss.flag, "E flag", "E no"),
                             oracle=np.where(miss.oracle_hit, "O hit", "O miss"))
            print("   full crosstab over the missed (oracle / teacher / emission): " + ", ".join(
                f"{'/'.join(k)} {v:.1%}" for k, v in ct.groupby(["oracle", "teacher", "emission"]).size().div(len(ct)).items()))
            # downstream-first order: emission flags it -> decoder with the real emission; else teacher hit -> emission;
            # else teacher (the GBM imitates the teacher)
            c2 = np.select([~miss.oracle_hit, miss.flag, miss.t_base_D], ["decoder (structural)", "decoder (real emission)", "emission"], "teacher")
            print("   downstream-first order: " + ", ".join(f"{k} {v:.1%}" for k, v in pd.Series(c2).value_counts(normalize=True).items())
                  + " | by type: " + "; ".join(f"{t}: " + ", ".join(f"{k} {v:.0%}" for k, v in pd.Series(c2[miss.type.values == t]).value_counts(normalize=True).items())
                                               for t in TYPES[:3]))


def report_oracle(orc):
    print("\n=== 4a. oracle emission (GT team soft q, GT dead soft 0.9), native ball_out; mean over matches ===")
    cols = ["spellF1", "pred_pm", "gt_pm", "d_share", "R<2s", "R2-5s", "R<5s", "R>=5s"] + [f"R<5s {t}" for t in TYPES]
    for gk in GT_KEYS:
        t = orc[orc.gtk == gk].groupby("config", sort=False)[cols].mean()
        print(f"\n-- GT {gk}")
        print(t.round(3).to_string())


def report_real(real, bk):
    print("\n=== 4b. relaxing the decoder with the REAL emission (mean over masks in a match, then matches; "
          "W/L vs v4 by match and by 5-min block) ===")
    cols = ["spellF1", "pred_pm", "d_share", "R<2s", "R2-5s", "R<5s", "R>=5s"] + [f"R<5s {t}" for t in TYPES]
    for gk in GT_KEYS:
        for cond in ("native", "aligned"):
            r = real[(real.gtk == gk) & (real.cond == cond)]
            pg = r.groupby(["config", "game"])[cols].mean()
            m = pg.groupby("config", sort=False).mean().reindex(list(REAL_CFGS))
            sf = pg.spellF1.unstack()
            b = bk[(bk.gtk == gk) & (bk.cond == cond)].groupby(["config", "game", "block"]).spellF1.mean().unstack(0)
            for c in REAL_CFGS:
                dg = sf.loc[c] - sf.loc["v4"]
                db = b[c] - b["v4"]
                m.loc[c, "d_v4"] = dg.mean()
                m.loc[c, "games"] = f"{(dg > 1e-9).sum()}/{(dg < -1e-9).sum()}"
                m.loc[c, "blocks"] = f"{(db > 1e-9).sum()}/{(db < -1e-9).sum()}/{len(db)}"
                m.loc[c, "blk_med_d"] = db.median()
                m.loc[c, "g1/g2/g3"] = " / ".join(f"{sf.loc[c, g]:.3f}" for g in sf.columns)
            print(f"\n-- GT {gk}, {cond}")
            print(m.round(3).to_string())


def report_teacher(tch):
    print("\n=== 2b. teacher definition sweep (native ball, GT D painted on top; mean over matches; "
          "P05 = share of teacher spells matched at IoU 0.5) ===")
    cols = ["spellF1", "P05", "pred_pm", "frame_acc", "R<2s", "R2-5s", "R<5s", "R>=5s"] + [f"R<5s {t}" for t in TYPES]
    for gk in GT_KEYS:
        print(f"\n-- GT {gk}")
        print(tch[tch.gtk == gk].groupby(["mode", "frames", "dist"])[cols].mean().round(3).to_string())


def report(sp=None, orc=None, real=None, bk=None, tch=None, dg=None):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    if sp is not None:
        report_spells(sp)
    if tch is not None:
        report_teacher(tch)
    if dg is not None:
        report_diag(dg)
    if orc is not None:
        report_oracle(orc)
    if real is not None:
        report_real(real, bk)


def rd(k):
    p = os.path.join(OUT, f"{k}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--report" in args:
        report(rd("spells"), rd("oracle"), rd("real"), rd("real_blocks"), rd("teacher"), rd("diag"))
        sys.exit()
    stages = [args[args.index("--stage") + 1]] if "--stage" in args else ["spells", "teacher", "diag", "oracle", "real"]
    bar_bv, _ = barath_inputs()
    p_dead = dead_probs(None)
    for st in stages:
        if st == "spells":
            report(sp=stage_spells(bar_bv, p_dead))
        elif st == "diag":
            report(dg=stage_diag(bar_bv, p_dead))
        elif st == "teacher":
            report(tch=stage_teacher(bar_bv, p_dead))
        elif st == "oracle":
            report(orc=stage_oracle(bar_bv, p_dead))
        else:
            report(None, None, *stage_real(bar_bv, p_dead))
