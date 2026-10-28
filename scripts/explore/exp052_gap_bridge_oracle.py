"""exp-052: gap-bridge oracles on Metrica (how many spellF1 points sit in each part of a ball gap).

Bench of exp-042 (rv03_metrica_official_gt): official-style GT (`mid`, plus `event` and `cross` as
robustness), native / donor (mode a) / aligned (mode b) ball masks, scoring per match and per 5-min block.

A "bridged gap" is a run of invisible-ball play frames >= 1 s (same definition as
gap_bridge_anatomy.py on BAR-ATH). Every prediction is the GT outside the bridged gaps; inside:
  O1      keep the team before the gap (no D);
  O1b     O1 + the GT D frames inside the gap;
  O2      perfect bridge: GT D; same team at both ends -> that team; different teams -> ONE change at the
          real first change (first non-D frame of another team; if it goes through a D, the change is
          at the D edge, which is the same for the non-D frames);
  O2-mid  as O2, change at the middle of the gap;
  O2-D    as O2, change at the end of the first GT D run in the gap (no D -> middle);
  O4      the whole GT (ceiling 1);
  v4      the exp-042 decoder (exp026_v5.decode, cached `base` probabilities) spliced: GT outside the gaps,
          v4's free decoding inside;
  v4-forced  the same decoder with the emissions outside the gaps pinned to the GT (team / dead
          probabilities set to 1-eps / eps), so the HMM knows the real ends; then spliced as above;
  v4-raw  the plain v4 prediction; v4|O1b, v4|O2, v4|O4: the reverse splice (v4 outside the gaps, the
          oracle inside), i.e. what each bridge is worth on top of the real system.
The "ends" are the last / next GT H/A label on frames outside the bridged gaps, inside the period
(a gap touching a period edge uses its only known end).

Also: gap anatomy by type (GT and v4-based, like BAR-ATH), GT possessions entirely inside a gap, and a
decomposition of the raw v4 error (per-IoU P/R, rate, recall by duration / visibility, causes of the
unmatched GT and predicted spells, counterfactual "only spells >= 5 s").
Metrica is public; BAR-ATH enters only as a visibility pattern.
    OMP_NUM_THREADS=4 uv run python scripts/explore/exp052_gap_bridge_oracle.py
"""
import os
import time

import numpy as np
import pandas as pd

import featlib
from common import pm
from exp026_v5 import FPS, GIDS, barath_inputs, dead_probs, decode, logit, sig
from metrica_lib import PITCH, load_game
from rvlib import spell_f1
import make_submission as ms
import rv03_metrica_official_gt as rv03

OUT = os.path.join(featlib.OUT, "exp052")
os.makedirs(OUT, exist_ok=True)
MIN_GAP = FPS
GT_KEYS = ("mid", "event", "cross")
DECOMP_GTS = ("mid", "cross")
VARIANTS = ("O1", "O1b", "O2", "O2-mid", "O2-D", "O4", "v4", "v4-forced", "v4-raw",
            "v4|O1b", "v4|O2", "v4|O4")
EPS = 1e-3
DUR_BINS = (0, 2, 5, 10, 30, np.inf)
DUR_NAMES = ("<2s", "2-5s", "5-10s", "10-30s", ">30s")
IOUS = tuple(pm.SPELL_IOUS)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# ----------------------------------------------------------------------------- gaps and ends
def bridged_gaps(vis, periods):
    out = []
    for a, b in periods:
        s, e = featlib.run_bounds(~vis[a:b])
        out += [(int(x) + a, int(y) + a + 1) for x, y in zip(s, e) if y + 1 - x >= MIN_GAP]
    return out


def gap_info(gt, gaps, periods, n):
    """Per gap: GT ends (outside bridged gaps), D inside, first change, GT switches, hidden other team."""
    in_gap = np.zeros(n, bool)
    for s, e in gaps:
        in_gap[s:e] = True
    t = np.where(~in_gap & (gt < 2), gt, -1).astype(float)
    t[t < 0] = np.nan
    ff, bf = np.full(n, -1), np.full(n, -1)
    for a, b in periods:
        sr = pd.Series(t[a:b])
        ff[a:b] = sr.ffill().fillna(-1).values
        bf[a:b] = sr.bfill().fillna(-1).values
    rows = []
    for s, e in gaps:
        pa, pb = next((a, b) for a, b in periods if a <= s < b)
        before = int(ff[s - 1]) if s - 1 >= pa else -1
        after = int(bf[e]) if e < pb else -1
        known = (before >= 0) + (after >= 0)
        before, after = (before if before >= 0 else after), (after if after >= 0 else before)
        seg = gt[s:e]
        isd = seg == 2
        teams = seg[~isd]
        j = np.flatnonzero((seg < 2) & (seg != before))
        seq = [before] + [int(x) for x in teams] + [after]
        sw = int(np.sum(np.diff(seq) != 0)) if before >= 0 else 0
        d_runs = featlib.run_bounds(isd)
        rows.append(dict(s=s, e=e, L=e - s, before=before, after=after, known=known, same=before == after,
                         hasD=bool(isd.any()), first_change=int(j[0]) + s if len(j) else e,
                         first_d_end=int(d_runs[1][0]) + 1 + s if len(d_runs[1]) else -1, gt_switches=sw,
                         other_inside=bool(before >= 0 and np.any(teams != before)) if before == after else False))
    return pd.DataFrame(rows), in_gap


def bridge(gt, info, variant):
    p = gt.copy()
    for r in info.itertuples():
        if r.before < 0:
            continue
        s, e, L = r.s, r.e, r.L
        isd = gt[s:e] == 2
        if variant == "O1":
            p[s:e] = r.before
            continue
        if variant == "O1b":
            p[s:e] = np.where(isd, 2, r.before)
            continue
        if r.same:
            c = L
        elif variant == "O2":
            c = r.first_change - s
        elif variant == "O2-D" and r.first_d_end >= 0:
            c = r.first_d_end - s
        else:  # O2-mid, O2-D without D
            c = L // 2
        team = np.where(np.arange(L) < c, r.before, r.after)
        p[s:e] = np.where(isd, 2, team)
    return p


def v4_ends(pred, s, e, limit=120 * FPS):
    """gap_bridge_anatomy.py definition on the v4 prediction: nearest H/A walking out of the gap."""
    def walk(i, step):
        for k in range(limit):
            j = i + step * k
            if j < 0 or j >= len(pred) or pred[j] == 3:
                return -1
            if pred[j] < 2:
                return int(pred[j])
        return -1
    seg = pred[s:e]
    b, a = walk(s - 1, -1), walk(e, 1)
    if b < 0 or a < 0:
        return None
    seq = [b] + [int(x) for x in seg[seg < 2]] + [a]
    return dict(v4_same=b == a, v4_hasD=bool((seg == 2).any()), v4_switches=int(np.sum(np.diff(seq) != 0)))


# ----------------------------------------------------------------------------- scoring helpers
def macro(gt, pred):
    return pm.macro_f1(pm.scored_confusion(pm.confusion(gt, pred)))


def hidden_spells(gt, in_gap, gap_id):
    runs = pm.valid_runs(gt)
    rows = []
    for a, b, k in pm.possession_spells(gt, runs):
        if not (in_gap[a] and gap_id[a] == gap_id[b - 1]):
            rows.append(dict(inside=False, dur=(b - a) / FPS))
            continue
        ld = a - 1 >= 0 and gt[a - 1] == 2
        rd = b < len(gt) and gt[b] == 2
        rows.append(dict(inside=True, dur=(b - a) / FPS, dside=int(ld) + int(rd)))
    return rows


def decompose(gt, pred, vis, minutes):
    """Raw v4 error decomposition at the official spell level (filled prediction)."""
    runs = pm.valid_runs(gt)
    filled = pm.fill_abstentions(pred.copy(), runs)
    sc = pm.spell_scores(gt, filled, runs)
    gs, ps = pm.possession_spells(gt, runs), pm.possession_spells(filled, runs)
    ov = pm.spell_overlaps(gs, ps)
    gflag = pm.matched_gt_flags(ov, len(gs), 0.5)
    # predicted side of the greedy match at 0.5
    pflag = np.zeros(len(ps), bool)
    used = set()
    for iou, gi, pj in ov:
        if iou < 0.5:
            break
        if gi in used or pflag[pj]:
            continue
        used.add(gi)
        pflag[pj] = True
    out = dict(n_gt=len(gs), n_pred=len(ps), gt_pm=len(gs) / minutes, pred_pm=len(ps) / minutes)
    for t in IOUS:
        d = sc["per_iou"][t]
        out.update({f"P@{t}": d["precision"], f"R@{t}": d["recall"], f"F1@{t}": d["f1"]})
    out["spellF1"] = sc["mean_f1"]
    pstart = np.array([a for a, _, _ in ps])
    gid_frame = np.full(len(gt), -1)
    for i, (a, b, _) in enumerate(gs):
        gid_frame[a:b] = i
    grows, prows = [], []
    for i, (a, b, k) in enumerate(gs):
        dur = (b - a) / FPS
        v = vis[a:b].mean()
        row = dict(dur=dur, dbin=DUR_NAMES[int(np.digitize(dur, DUR_BINS[1:-1], right=False))],
                   vbin="visible" if v == 1 else "hidden" if v == 0 else "partial", matched=bool(gflag[i]))
        if not gflag[i]:
            pr = filled[a:b]
            shares = [np.mean(pr == k), np.mean((pr < 2) & (pr != k)), np.mean(pr == 2)]
            top = int(np.argmax(shares))
            lo, hi = np.searchsorted(pstart, a, "right") - 1, np.searchsorted(pstart, b)

            def cands(team):
                return [(min(b, pb) - max(a, pa), pb - pa) for pa, pb, pk in ps[max(lo, 0):hi]
                        if pk == team and pb > a and pa < b]
            if top == 1:
                oi, ol = max(cands(1 - k), default=(0, 0))
                # the other team's predicted spell runs over it from a neighbouring possession
                cause = "covered by other-team neighbour" if oi >= 0.5 * (b - a) and ol > b - a else "wrong team"
            elif top == 2:
                cause = "inside pred D"
            else:
                same = cands(k)
                best_int, best_len = max(same, default=(0, 0))
                if best_int >= 0.5 * (b - a) and best_len > b - a:
                    cause = "merged in longer same-team pred"
                elif len(same) >= 2:
                    cause = "cut in pieces"
                else:
                    cause = "shifted border"
            row["cause"] = cause
        grows.append(row)
    for j, (a, b, k) in enumerate(ps):
        if pflag[j]:
            continue
        g = gt[a:b]
        shares = [np.mean(g == k), np.mean((g < 2) & (g != k)), np.mean(g == 2)]
        top = int(np.argmax(shares))
        if top == 1:
            ids = gid_frame[a:b][(gid_frame[a:b] >= 0) & (g < 2) & (g != k)]
            main = np.bincount(ids).argmax()
            ga, gb, _ = gs[main]
            inside = (min(b, gb) - max(a, ga)) >= 0.9 * (b - a) and gb - ga > b - a
            cause = "flicker inside other-team GT" if inside else "wrong team"
        elif top == 2:
            cause = "invented in GT D"
        else:
            ids = gid_frame[a:b]
            ids = np.unique(ids[(ids >= 0) & (g == k)])
            main_id = np.bincount(gid_frame[a:b][(gid_frame[a:b] >= 0) & (g == k)]).argmax()
            if gflag[main_id]:
                cause = "fragment of matched GT"
            elif len(ids) >= 2:
                cause = "merges several GT"
            else:
                cause = "shifted border"
        prows.append(dict(cause=cause, dur=(b - a) / FPS))
    long_n = int(sum((b - a) >= 5 * FPS for a, b, _ in gs))
    out["cf_long_real_npred"] = 2 * long_n / (len(ps) + len(gs))
    out["cf_long_ideal"] = 2 * long_n / (long_n + len(gs))
    out["long_share"] = long_n / len(gs)
    return out, grows, prows


# ----------------------------------------------------------------------------- main
def main():
    bar_bv, _ = barath_inputs()
    p_dead = dead_probs(None)
    res, blocks, gaps_rows, hid_rows, dec_rows, gdec, pdec = [], [], [], [], [], [], []
    for gid in GIDS:
        g = load_game(gid)
        z = np.load(os.path.join(featlib.OUT, f"exp026_game{gid}.npz"))
        periods = [tuple(map(int, p)) for p in z["periods"]]
        dmin, near_team = z["dmin"], z["near_team"]
        n = len(g.period)
        play = np.zeros(n, bool)
        for a, b in periods:
            play[a:b] = True
        gts = rv03.official_style_gts(g)[0]
        for k in gts:
            gts[k][~play] = 3
        native = np.isfinite(g.ball[:, 0])
        L, W = PITCH
        bx, by = g.ball[:, 0], g.ball[:, 1]
        with np.errstate(invalid="ignore"):
            ball_out = (bx < -ms.OUT_MARGIN) | (bx > L + ms.OUT_MARGIN) | (by < -ms.OUT_MARGIN) | (by > W + ms.OUT_MARGIN)
        masks = {"native": native, **rv03.donor_masks(native, play, bar_bv),
                 **rv03.aligned_masks(g, native, periods, bar_bv)}
        team = featlib.timed_team_labels(dmin, near_team, native, periods, "base")
        prior = float(np.mean(team[play & native & (team >= 0)] == 1))
        c = np.load(os.path.join(featlib.OUT, f"exp026_probs_game{gid}.npz"))
        p_free, p_ball = c["p_free"], c["p_ball"]
        pv = sig(logit(p_ball) + logit(p_free) - logit(prior))
        minutes = play.sum() / FPS / 60
        for mk, vis in masks.items():
            cond = mk.split()[0]
            p_team = np.where(vis, pv, p_free)
            raw = decode(p_team, p_dead[gid], prior, periods, vis, ball_out)
            gaps = bridged_gaps(vis, periods)
            for gk, gt in gts.items():
                info, in_gap = gap_info(gt, gaps, periods, n)
                gap_id = np.full(n, -1)
                for i, (s, e) in enumerate(gaps):
                    gap_id[s:e] = i
                known = play & ~in_gap
                pt_f = np.where(known, np.where(gt == 1, 1 - EPS, np.where(gt == 0, EPS, prior)), p_team)
                pd_f = np.where(known, np.where(gt == 2, 1 - EPS, EPS), p_dead[gid])
                forced = decode(pt_f, pd_f, prior, periods, vis, ball_out)
                preds = {v: bridge(gt, info, v) for v in ("O1", "O1b", "O2", "O2-mid", "O2-D")}
                preds["O4"] = gt.copy()
                preds["v4"] = np.where(in_gap, raw, gt).astype(np.int8)
                preds["v4-forced"] = np.where(in_gap, forced, gt).astype(np.int8)
                preds["v4-raw"] = raw
                for v in ("O1b", "O2", "O4"):  # the reverse splice: v4 outside the gaps, oracle inside
                    preds[f"v4|{v}"] = np.where(in_gap, preds[v], raw).astype(np.int8)
                for v, p in preds.items():
                    res.append(dict(game=gid, mask=mk, cond=cond, gt=gk, variant=v, spellF1=spell_f1(gt, p),
                                    macroF1=macro(gt, p)))
                    blocks += [dict(game=gid, block=b, mask=mk, cond=cond, gt=gk, variant=v, spellF1=s)
                               for b, s in rv03.block_scores(gt, p, periods)]
                ii = info.assign(game=gid, mask=mk, cond=cond, gt=gk, play=play.sum())
                v4e = [v4_ends(raw, r.s, r.e) or dict(v4_same=None, v4_hasD=None, v4_switches=None)
                       for r in info.itertuples()]
                gaps_rows.append(pd.concat([ii, pd.DataFrame(v4e, index=ii.index)], axis=1))
                hid_rows += [dict(game=gid, mask=mk, cond=cond, gt=gk, **h) for h in hidden_spells(gt, in_gap, gap_id)]
                if gk in DECOMP_GTS and cond in ("native", "aligned"):
                    d, gr, pr = decompose(gt, raw, vis, minutes)
                    tag = dict(game=gid, mask=mk, cond=cond, gt=gk)
                    dec_rows.append(dict(**tag, **d))
                    gdec += [dict(**tag, **r) for r in gr]
                    pdec += [dict(**tag, **r) for r in pr]
            log(f"game {gid} {mk}: " + "  ".join(f"{r['variant']} {r['spellF1']:.3f}" for r in res[-len(VARIANTS) * len(GT_KEYS):]
                                                 if r["gt"] == "mid"))
        del z, dmin, near_team, g
    tabs = dict(results=pd.DataFrame(res), blocks=pd.DataFrame(blocks), gaps=pd.concat(gaps_rows),
                hidden=pd.DataFrame(hid_rows), decomp=pd.DataFrame(dec_rows), gt_spells=pd.DataFrame(gdec),
                pred_unmatched=pd.DataFrame(pdec))
    for k, v in tabs.items():
        v.to_csv(os.path.join(OUT, f"{k}.csv"), index=False)
    report(**tabs)


# ----------------------------------------------------------------------------- report
def report(results, blocks, gaps, hidden, decomp, gt_spells, pred_unmatched):
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    print("\n=== gap anatomy (GT mid; bridged gaps >= 1 s; mean over masks, pooled over matches) ===")
    gm = gaps[gaps["gt"] == "mid"]
    for cond in ("native", "donor", "aligned"):
        x = gm[gm.cond == cond]
        nmask = x["mask"].nunique()
        play = x.groupby(["game", "mask"]).play.first().sum()
        print(f"\n-- {cond}: bridged share of play {x.L.sum() / play:.1%}; gaps/mask {len(x) / nmask:.0f}; "
              f"one end only (period edge) {np.mean(x.known < 2):.1%}")
        x = x.assign(kind=np.char.add(np.where(x.same, "same", "diff"), np.where(x.hasD, "+D", " noD")))
        t = x.groupby("kind").agg(gaps=("L", "size"), frames=("L", "sum"), med_s=("L", "median"))
        t["gaps"] = t.gaps / nmask
        t["frames"] = t.frames / x.L.sum()
        t["med_s"] = t.med_s / FPS
        t["gt_minimal_switches"] = x.groupby("kind").apply(
            lambda q: np.mean(q.gt_switches == np.where(q.same, 0, 1)), include_groups=False)
        t["hidden_other_team(count)"] = x.groupby("kind").apply(lambda q: q.other_inside.mean(), include_groups=False)
        t["hidden_other_team(frames)"] = x.groupby("kind").apply(
            lambda q: (q.L * q.other_inside).sum() / q.L.sum(), include_groups=False)
        print(t.round(3).to_string())
        same = x[x.same]
        print(f"same-end gaps hiding another team (A->B->A): {same.other_inside.mean():.1%} of gaps, "
              f"{(same.L * same.other_inside).sum() / same.L.sum():.1%} of their frames; by length: "
              + ", ".join(f"{lab} {q.other_inside.mean():.1%} (n={len(q) / nmask:.0f})" for lab, q in
                          same.groupby(pd.cut(same.L / FPS, [1, 3, 10, 30, np.inf], right=False), observed=True)))
        y = x.dropna(subset=["v4_same"])
        y = y.assign(v4kind=np.char.add(np.where(y.v4_same.astype(bool), "same", "diff"),
                                        np.where(y.v4_hasD.astype(bool), "+D", " noD")))
        fr = y.groupby("v4kind").L.sum() / y.L.sum()
        mn = y.groupby("v4kind").apply(lambda q: np.mean(q.v4_switches == np.where(q.v4_same.astype(bool), 0, 1)),
                                       include_groups=False)
        print("v4-based types (as BAR-ATH): " + ", ".join(f"{k} {fr[k]:.1%} (v4 minimal {mn[k]:.1%})" for k in fr.index)
              + f"; v4 same-end frames {fr.filter(like='same').sum():.1%}")

    print("\n=== GT possessions entirely inside a bridged gap (mean over masks, summed over matches) ===")
    for gk in ("mid", "event"):
        for cond in ("native", "donor", "aligned"):
            h = hidden[(hidden["gt"] == gk) & (hidden.cond == cond)]
            nmask = h["mask"].nunique()
            ins = h[h.inside]
            parts = ", ".join(f"D on {k} side(s): {len(q) / nmask:.0f} (med {q.dur.median():.1f} s)"
                              for k, q in ins.groupby("dside"))
            print(f"{gk:6s} {cond:8s}: {len(ins) / nmask:.0f} of {len(h) / nmask:.0f} ({len(ins) / len(h):.1%}), "
                  f"median {ins.dur.median():.1f} s, frames {ins.dur.sum() / h.dur.sum():.1%} of possession time | {parts}")

    print("\n=== oracle scores (mean over masks inside a match, then over matches) ===")
    for gk in GT_KEYS:
        for cond in ("native", "donor", "aligned"):
            r = results[(results["gt"] == gk) & (results.cond == cond)]
            pg = r.groupby(["variant", "game"])[["spellF1", "macroF1"]].mean()
            sf = pg.spellF1.unstack()
            b = blocks[(blocks["gt"] == gk) & (blocks.cond == cond)].groupby(["variant", "game", "block"]).spellF1.mean().unstack(0)
            rows = []
            for v in VARIANTS:
                db = b[v] - b["O1b"]
                dg = sf.loc[v] - sf.loc["O1b"]
                rows.append(dict(variant=v, spellF1=sf.loc[v].mean(), macroF1=pg.macroF1.unstack().loc[v].mean(),
                                 **{f"g{k}": sf.loc[v, k] for k in sf.columns}, d_O1b=dg.mean(),
                                 games_WL=f"{int((dg > 1e-9).sum())}/{int((dg < -1e-9).sum())}",
                                 blocks_WL=f"{int((db > 1e-9).sum())}/{int((db < -1e-9).sum())}/{len(db)}"))
            t = pd.DataFrame(rows).set_index("variant")
            s = t.spellF1
            print(f"\n-- GT {gk}, {cond} masks: (a) O2-O1b {s['O2'] - s['O1b']:+.3f}  (b) O1b-O1 {s['O1b'] - s['O1']:+.3f}  "
                  f"(c) O4-O2 {s['O4'] - s['O2']:+.3f}  | O2-v4 {s['O2'] - s['v4']:+.3f}  O2-v4forced {s['O2'] - s['v4-forced']:+.3f}"
                  f"  v4-v4raw {s['v4'] - s['v4-raw']:+.3f} | on v4: O1b {s['v4|O1b'] - s['v4-raw']:+.3f}"
                  f" O2 {s['v4|O2'] - s['v4-raw']:+.3f} O4 {s['v4|O4'] - s['v4-raw']:+.3f}")
            print(t.round(3).to_string())

    print("\n=== decomposition of the raw v4 error (mean over masks, then matches) ===")
    for gk in DECOMP_GTS:
        for cond in ("native", "aligned"):
            d = decomp[(decomp["gt"] == gk) & (decomp.cond == cond)].groupby("game").mean(numeric_only=True).mean()
            print(f"\n-- GT {gk}, {cond}: spellF1 {d.spellF1:.3f}; GT {d.gt_pm:.2f}/min, pred {d.pred_pm:.2f}/min, "
                  f"recall ceiling n_pred/n_gt {min(1, d.n_pred / d.n_gt):.3f} ({d.n_pred / d.n_gt:.3f})")
            print("   IoU   " + "  ".join(f"{t:>5}" for t in IOUS))
            for m_ in ("P", "R", "F1"):
                print(f"   {m_:<5} " + "  ".join(f"{d[f'{m_}@{t}']:.3f}" for t in IOUS))
            print(f"   counterfactual: all GT >= 5 s matched, none < 5 s ({d.long_share:.1%} of GT spells are >= 5 s): "
                  f"F1 with the real n_pred {d.cf_long_real_npred:.3f}; with n_pred = n_long {d.cf_long_ideal:.3f}")
            gsp = gt_spells[(gt_spells["gt"] == gk) & (gt_spells.cond == cond)]
            nmask = gsp["mask"].nunique()
            for col, order in (("dbin", DUR_NAMES), ("vbin", ("visible", "partial", "hidden"))):
                q = gsp.groupby(col).agg(share=("matched", "size"), recall=("matched", "mean"))
                q["share"] = q.share / len(gsp)
                print(f"   recall@0.5 by {col}: " + ", ".join(f"{k} {q.recall[k]:.3f} ({q.share[k]:.1%})" for k in order if k in q.index))
            um = gsp[~gsp.matched]
            print(f"   unmatched GT ({len(um) / nmask / 3:.0f}/match of {len(gsp) / nmask / 3:.0f}): "
                  + ", ".join(f"{k} {v:.1%}" for k, v in um.cause.value_counts(normalize=True).items())
                  + f"; median dur {um.dur.median():.1f} s")
            pu = pred_unmatched[(pred_unmatched["gt"] == gk) & (pred_unmatched.cond == cond)]
            print(f"   unmatched pred ({len(pu) / nmask / 3:.0f}/match): "
                  + ", ".join(f"{k} {v:.1%}" for k, v in pu.cause.value_counts(normalize=True).items())
                  + f"; median dur {pu.dur.median():.1f} s")


def report_from_csv():
    rd = lambda k: pd.read_csv(os.path.join(OUT, f"{k}.csv"))  # noqa: E731
    report(**{k: rd(k) for k in ("results", "blocks", "gaps", "hidden", "decomp", "gt_spells", "pred_unmatched")})


if __name__ == "__main__":
    import sys
    report_from_csv() if "--report" in sys.argv else main()
