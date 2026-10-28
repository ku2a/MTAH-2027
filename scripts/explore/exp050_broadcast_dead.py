"""exp-050: broadcast replays / close-ups (no broadcast homography) and the dead-ball state.

BR22  the broadcast as a GT-free judge of D: episode precision (predicted D episodes >= 2 s that
      contain some no-homography stretch) and recall (no-homography stretches >= 2 s covered >= 80%
      by D), overall and on the real tactical ball gaps, per 5-min block and per half.
BR4   the same signal as evidence for D in the HMM: logit(p_dead') = logit(p_dead) + delta(f), with
      delta calibrated ONLY on visible-ball frames against v4's own D (pseudo-label) and cross-fitted
      by half (calibrated on one half, applied to the other).
RV12  GT-free validator: v4 D episodes that happen with the ball visible are hidden (window = episode
      plus lead / tail margins sampled from how real gaps surround v4 D episodes) and re-decoded;
      recall (IoU >= 0.5 with the unhidden v4 episode), edge errors, false D, spellF1 per block.
Guard full-match change vs v4 (frames changed, possessions/min, D share, D episodes, D in real gaps).

Aggregate statistics only. The public window (+-1 min) is excluded from calibration and evaluation.
    uv run python scripts/explore/exp050_broadcast_dead.py
RV12b same idea with a target independent of p_dead: visible out-of-pitch frames must be D.
Outputs: out/explore/exp050/{run.txt, judge.csv, guard.csv, llr.csv, rv12*.csv}
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.linear_model import LogisticRegression

from rvlib import BLOCK, FPS, ROOT, block_starts, decode, load_build, poss_per_min, spell_f1
import make_submission as ms
from broadcast_map import BC_HOMOGRAPHY, broadcast_homography_on_tactical, tactical_to_broadcast
from common import HI, LO
from featlib import MARGIN
from hmm3 import CLIP, episodes

OUT = os.path.join(ROOT, "out", "explore", "exp050")
os.makedirs(OUT, exist_ok=True)


class Tee:
    def __init__(self, path):
        self.f = open(path, "w")

    def write(self, s):
        sys.__stdout__.write(s)
        self.f.write(s)

    def flush(self):
        sys.__stdout__.flush()
        self.f.flush()


sys.stdout = Tee(os.path.join(OUT, "run.txt"))

MIN_EP = 2 * FPS          # BR22 episode / stretch minimum length
COVER = 0.8               # BR22 recall: share of the stretch inside D
SEEDS = (0, 1, 2)         # RV12 margin draws
MARGIN_CAP = 15 * FPS     # RV12: cap on sampled lead / tail margins
SEP = 60 * FPS            # RV12: min separation between windows hidden in the same decode

# ---------------------------------------------------------------- data
m4 = load_build("v4")
n = len(m4["bv"])
bv = m4["bv"].astype(bool)
periods = m4["periods"]
per = np.zeros(n, bool)
half = np.full(n, -1)
for i, (a, b) in enumerate(periods):
    per[a:b] = True
    half[a:b] = i
pub = np.zeros(n, bool)
pub[LO - MARGIN:HI + MARGIN] = True
_, valid = broadcast_homography_on_tactical(n)
bmap = tactical_to_broadcast(n)
n_bc = int(pd.read_csv(BC_HOMOGRAPHY, usecols=["frame"]).frame.max()) + 1
mapped = (bmap >= 0) & (bmap < n_bc)
inv = mapped & ~valid
dom = per & mapped & ~pub
starts = block_starts(periods)
blk = np.full(n, -1)
for k, s in enumerate(starts):
    blk[s:s + BLOCK] = k
print(f"frames: periods {per.sum()}, mapped to broadcast {np.sum(per & mapped)}, domain (no public window) {dom.sum()}; "
      f"no-homography share in domain {inv[dom].mean():.1%}; ball visible in domain {bv[dom].mean():.1%}; "
      f"5-min blocks {len(starts)}")

pred4 = decode(m4, bv)


# ---------------------------------------------------------------- BR22 judge
def runs_at_least(mask, k):
    out = np.zeros(n, bool)
    for s, e in episodes(mask):
        if e - s >= k:
            out[s:e] = True
    return out


inv_eps = [(s, e) for s, e in episodes(inv & dom) if e - s >= MIN_EP]


def judge_table(pred):
    rows = []
    for s, e in episodes((pred == 2) & dom):
        if e - s >= MIN_EP:
            rows.append(("D", s, e, inv[s:e].any(), (~bv[s:e]).mean() >= .5))
    for s, e in inv_eps:
        rows.append(("inv", s, e, (pred[s:e] == 2).mean() >= COVER, (~bv[s:e]).mean() >= .5))
    t = pd.DataFrame(rows, columns=["kind", "s", "e", "hit", "gap"])
    t["half"] = half[t.s.values]
    t["block"] = blk[t.s.values]
    return t


def pr(t, sel=None):
    t = t if sel is None else t[sel]
    p = t.hit[t.kind == "D"].mean()
    r = t.hit[t.kind == "inv"].mean()
    f = 2 * p * r / (p + r) if p + r > 0 else np.nan
    return p, r, f, int((t.kind == "D").sum()), int((t.kind == "inv").sum())


def judge_summary(name, pred, verbose=True):
    t = judge_table(pred)
    out = dict(variant=name)
    for scope, sel in (("all", None), ("gap", t.gap)):
        tt = t if sel is None else t[sel]
        out[f"{scope}_prec"], out[f"{scope}_rec"], out[f"{scope}_f1"], out[f"{scope}_nD"], out[f"{scope}_ninv"] = pr(tt)
        for h in (0, 1):
            p, r, f, _, _ = pr(tt, tt.half == h)
            out[f"{scope}_h{h + 1}_prec"], out[f"{scope}_h{h + 1}_rec"], out[f"{scope}_h{h + 1}_f1"] = p, r, f
        bp = [pr(tt, tt.block == k)[:2] for k in range(len(starts))]
        bp = np.array(bp, float)
        out[f"{scope}_blk_prec_p25_50_75"] = np.nanpercentile(bp[:, 0], [25, 50, 75]).round(2).tolist()
        out[f"{scope}_blk_rec_p25_50_75"] = np.nanpercentile(bp[:, 1], [25, 50, 75]).round(2).tolist()
    if verbose:
        print(f"  {name:<22} all: P {out['all_prec']:.0%} R {out['all_rec']:.0%} (nD {out['all_nD']}, ninv {out['all_ninv']}) "
              f"| h1 P {out['all_h1_prec']:.0%} R {out['all_h1_rec']:.0%} | h2 P {out['all_h2_prec']:.0%} R {out['all_h2_rec']:.0%} "
              f"|| gaps: P {out['gap_prec']:.0%} R {out['gap_rec']:.0%} (nD {out['gap_nD']}, ninv {out['gap_ninv']}) "
              f"h1 {out['gap_h1_prec']:.0%}/{out['gap_h1_rec']:.0%} h2 {out['gap_h2_prec']:.0%}/{out['gap_h2_rec']:.0%}")
    return out


# ---------------------------------------------------------------- variants
def with_dparams(m, **kw):
    def f(vis, **ov):
        old = ms.D_PARAMS
        ms.D_PARAMS = dict(old, **kw)
        try:
            return decode(m, vis, **ov)
        finally:
            ms.D_PARAMS = old
    return f


m5 = load_build("v5") if os.path.exists(rvlib_path := os.path.join(ROOT, "out", "cache", "build_v5.npz")) else None
REF = {"v4": lambda vis: decode(m4, vis)}
if m5 is not None:
    REF["v5@0.4 (v5b)"] = lambda vis: decode(m5, vis, temp=0.4)
    REF["v5@0.2"] = lambda vis: decode(m5, vis)
for k, v in (("bias", -1.0), ("bias", 0.0), ("min_dead_s", 2.0), ("min_dead_s", 6.0), ("temp_d", 0.2), ("temp_d", 0.45),
             ("mean_dead_s", 25.0), ("stops_per_min", 0.6)):
    REF[f"v4 {k}={v}"] = with_dparams(m4, **{k: v})

print("\n=== BR22 judge on reference variants (domain excludes the public window) ===")
judge_rows = [judge_summary(k, f(bv)) for k, f in REF.items()]
jr = pd.DataFrame(judge_rows)
for scope in ("all", "gap"):
    a, b = jr[f"{scope}_h1_f1"].values, jr[f"{scope}_h2_f1"].values
    tau = kendalltau(a, b)
    print(f"  ranking stability ({scope}, F1 of P and R, {len(a)} variants): Kendall tau h1 vs h2 = {tau.statistic:.2f} (p {tau.pvalue:.3f}); "
          f"best h1 '{jr.variant[np.argmax(a)]}', best h2 '{jr.variant[np.argmax(b)]}'")
    for met in ("prec", "rec"):
        a2, b2 = jr[f"{scope}_h1_{met}"].values, jr[f"{scope}_h2_{met}"].values
        print(f"    {met}: tau h1 vs h2 = {kendalltau(a2, b2).statistic:.2f}")

# ---------------------------------------------------------------- BR4 features and calibration
inv1 = runs_at_least(inv, FPS)  # drop sub-second homography dropouts
c = np.r_[0, np.cumsum(inv1)]
idx = np.arange(n)


def window_count(back, fwd):
    """# of inv1 frames in [t - fwd, t + back] (back = look-ahead: the replay starts after the stop)."""
    lo = np.clip(idx - fwd, 0, n)
    hi = np.clip(idx + back + 1, 0, n)
    return c[hi] - c[lo], hi - lo


def dilate(mask, back, fwd):
    cc = np.r_[0, np.cumsum(mask)]
    return (cc[np.clip(idx + back + 1, 0, n)] - cc[np.clip(idx - fwd, 0, n)]) > 0


cnt, width = window_count(8 * FPS, 2 * FPS)
frac = cnt / width
long_ = runs_at_least(inv1, 5 * FPS)
FEATS = {
    "ind": inv1.astype(int),
    "dil5": dilate(inv1, 5 * FPS, 2 * FPS).astype(int),
    "dil8": dilate(inv1, 8 * FPS, 2 * FPS).astype(int),
    "smooth": np.digitize(frac, [1e-9, 1 / 3, 2 / 3]),  # 0 none, 1-3 share of the [-2 s, +8 s] window
    "longshort": np.where(dilate(long_, 5 * FPS, 2 * FPS), 2, dilate(inv1 & ~long_, 5 * FPS, 2 * FPS).astype(int)),
}
for k in FEATS:
    FEATS[k] = np.where(mapped & per, FEATS[k], -1)  # -1 = no broadcast -> no change

y4 = pred4 == 2
calib_base = dom & bv
print(f"\n=== BR4 calibration (visible-ball frames, pseudo-label = v4 D; domain without public window) ===")
print(f"  P(no-homography | v4 D, ball visible) = {inv[calib_base & y4].mean():.1%}; P(... | v4 live, visible) = {inv[calib_base & ~y4].mean():.1%}")
print(f"  P(no-homography | v4 D, real gap)     = {inv[dom & ~bv & y4].mean():.1%}; P(... | v4 live, gap)     = {inv[dom & ~bv & ~y4].mean():.1%}")
print(f"  v4 D share: ball visible {y4[calib_base].mean():.1%}, real gaps {y4[dom & ~bv].mean():.1%}")


def llr_table(level, sel):
    """Laplace-smoothed log P(level | D) / P(level | live) on frames `sel`."""
    L = int(level.max()) + 1
    nd = np.bincount(level[sel & y4], minlength=L) + 1.0
    nl = np.bincount(level[sel & ~y4], minlength=L) + 1.0
    return np.log(nd / nd.sum()) - np.log(nl / nl.sum())


def lr_table(level, sel):
    """Logistic regression y ~ logit(p_dead) + one-hot(level); returns w_L / coef_logit (level 0 = 0)."""
    L = int(level.max()) + 1
    p = np.clip(m4["p_dead"][sel], CLIP, 1 - CLIP)
    X = np.column_stack([np.log(p / (1 - p))] + [(level[sel] == j).astype(float) for j in range(1, L)])
    lr = LogisticRegression(C=1e4, max_iter=1000).fit(X, y4[sel])
    return np.r_[0.0, lr.coef_[0][1:] / lr.coef_[0][0]], lr.coef_[0][0]


llr_rows = []
DELTA = {}  # (feat, calib) -> per-frame delta (cross-fitted by half)
for fk, lev in FEATS.items():
    for calib in ("nb", "pos", "lr"):
        if calib == "lr" and fk not in ("dil5", "longshort"):
            continue
        delta = np.zeros(n)
        for h in (0, 1):
            sel = calib_base & (half == h) & (lev >= 0)
            if calib == "lr":
                tab, b_logit = lr_table(np.maximum(lev, 0), sel)
            else:
                tab = llr_table(np.maximum(lev, 0), sel)
                tab = np.maximum(tab, 0) if calib == "pos" else tab
                b_logit = np.nan
            tgt = (half == 1 - h) & (lev >= 0)  # apply to the OTHER half
            delta[tgt] = tab[lev[tgt]]
            llr_rows.append(dict(feat=fk, calib=calib, calib_half=h + 1, table=np.round(tab, 2).tolist(),
                                 coef_logit=round(float(b_logit), 2),
                                 level_share_D=np.round(np.bincount(np.maximum(lev, 0)[sel & y4], minlength=len(tab)) / max((sel & y4).sum(), 1), 3).tolist(),
                                 level_share_live=np.round(np.bincount(np.maximum(lev, 0)[sel & ~y4], minlength=len(tab)) / max((sel & ~y4).sum(), 1), 3).tolist()))
        DELTA[(fk, calib)] = delta
llr = pd.DataFrame(llr_rows)
llr.to_csv(os.path.join(OUT, "llr.csv"), index=False)
with pd.option_context("display.width", 250, "display.max_colwidth", 60):
    print(llr.to_string(index=False))


def logit(p):
    p = np.clip(p, CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


def br4(fk, calib, app, alpha=1.0):
    p_adj = 1 / (1 + np.exp(-(logit(m4["p_dead"]) + alpha * DELTA[(fk, calib)])))

    def f(vis):
        p = p_adj if app == "all" else np.where(vis, m4["p_dead"], p_adj)
        return decode(m4, vis, p_dead=p)
    return f


BR4 = {}
for (fk, calib) in DELTA:
    for app in ("all", "gap"):
        BR4[f"{fk}-{calib}-{app}"] = br4(fk, calib, app)

# ---------------------------------------------------------------- guard (RV2-like) and judge on BR4
d_eps4 = episodes(y4 & per)


def guard(name, pred):
    eps = [(s, e) for s, e in episodes((pred == 2) & per)]
    return dict(variant=name, frames_changed=int(np.sum((pred != pred4) & per)),
                changed_pct=float(np.mean((pred != pred4)[per])), poss_per_min=poss_per_min(pred, periods),
                D_share=float(np.mean(pred[per] == 2)), n_D=len(eps), D_med_s=float(np.median([e - s for s, e in eps]) / FPS),
                D_in_gaps=float(np.mean(pred[per & ~bv] == 2)), D_in_visible=float(np.mean(pred[per & bv] == 2)))


ALL = dict(REF)
ALL.update(BR4)
print("\n=== Guard (full match, real ball) and BR22 judge on BR4 variants (each half judged with weights calibrated on the other: "
      "CIRCULAR, the judge signal is the feature) ===")
guard_rows, unhidden = [], {}
for k, f in ALL.items():
    p = f(bv)
    unhidden[k] = p
    guard_rows.append(guard(k, p))
    if k in BR4:
        judge_rows.append(judge_summary(k, p))
gr = pd.DataFrame(guard_rows)
gr.to_csv(os.path.join(OUT, "guard.csv"), index=False)
with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
    print(gr.to_string(index=False))
jr = pd.DataFrame(judge_rows)
jr.to_csv(os.path.join(OUT, "judge.csv"), index=False)

# ---------------------------------------------------------------- RV12
print("\n=== RV12: hide v4 D episodes that happen with the ball visible ===")
gid = np.full(n, -1)
gaps = episodes(~bv & per)
for i, (s, e) in enumerate(gaps):
    gid[s:e] = i
lead, tail = [], []
for s, e in d_eps4:
    g = gid[s]
    if g >= 0 and gid[e - 1] == g and (~bv[s:e]).all():
        gs, ge = gaps[g]
        lead.append(s - gs)
        tail.append(ge - e)
lead, tail = np.array(lead), np.array(tail)
print(f"  margins from {len(lead)} v4 D episodes inside a real gap: lead p25/50/75 = {np.percentile(lead, [25, 50, 75]) / FPS} s, "
      f"tail = {np.percentile(tail, [25, 50, 75]) / FPS} s (capped at {MARGIN_CAP / FPS:.0f} s)")
lead, tail = np.minimum(lead, MARGIN_CAP), np.minimum(tail, MARGIN_CAP)

targets = [(s, e) for s, e in d_eps4 if e - s >= MIN_EP and dom[s:e].all() and bv[s:e].mean() >= .9]
tgt_inv = np.array([inv[max(s - 5 * FPS, 0):e + 5 * FPS].any() for s, e in targets])
print(f"  targets: {len(targets)} v4 D episodes >= 2 s, >= 90% ball visible, inside the broadcast-mapped domain; "
      f"median {np.median([e - s for s, e in targets]) / FPS:.1f} s; with a no-homography stretch within +-5 s: {tgt_inv.mean():.0%}")

designs = []  # per seed: list of groups, each a list of (target index, ws, we)
for seed in SEEDS:
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(lead), len(targets))
    wins = []
    for i, (s, e) in enumerate(targets):
        a, b = periods[half[s]]
        wins.append((i, max(s - lead[pick[i]], a), min(e + tail[pick[i]], b)))
    groups = []
    for w in wins:
        for g in groups:
            if w[1] - g[-1][2] >= SEP:
                g.append(w)
                break
        else:
            groups.append([w])
    designs.append(groups)
print(f"  decodes per variant: {sum(len(g) for g in designs)} ({len(SEEDS)} seeds x ~{len(designs[0])} groups)")

RV12_VARIANTS = ["v4"] + list(BR4)
rv_rows, blk_rows = [], []
for vk in RV12_VARIANTS:
    f = ALL[vk]
    for seed, groups in zip(SEEDS, designs):
        for gi, g in enumerate(groups):
            vis = bv.copy()
            for _, ws, we in g:
                vis[ws:we] = False
            ph = f(vis)
            dm = ph == 2
            deps = episodes(dm)
            dst = np.array([s for s, _ in deps])
            for i, ws, we in g:
                s, e = targets[i]
                k0 = max(np.searchsorted(dst, ws, side="right") - 1, 0)
                best, bse = 0.0, None
                n_false = 0
                for ps, pe in deps[k0:]:
                    if ps >= we:
                        break
                    if pe <= ws:
                        continue
                    inter = min(e, pe) - max(s, ps)
                    if inter <= 0:
                        n_false += 1
                        continue
                    iou = inter / (max(e, pe) - min(s, ps))
                    if iou > best:
                        best, bse = iou, (ps, pe)
                tmask = np.zeros(we - ws, bool)
                tmask[s - ws:e - ws] = True
                win_d = dm[ws:we]
                rv_rows.append(dict(variant=vk, seed=seed, target=i, half=half[s] + 1, block=blk[s], bc_signal=tgt_inv[i],
                                    iou=best, hit=best >= .5,
                                    start_err=abs(bse[0] - s) / FPS if best >= .5 else np.nan,
                                    end_err=abs(bse[1] - e) / FPS if best >= .5 else np.nan,
                                    false_D_s=np.sum(win_d & ~tmask) / FPS, false_eps=n_false,
                                    missed_s=np.sum(~win_d & tmask) / FPS))
            for k in sorted({blk[ws] for _, ws, _ in g if blk[ws] >= 0}):
                gt = np.full(n, 3, np.int8)
                gt[starts[k]:starts[k] + BLOCK] = pred4[starts[k]:starts[k] + BLOCK]
                blk_rows.append(dict(variant=vk, seed=seed, group=gi, block=k, spellF1=spell_f1(gt, ph)))
    print(f"  done {vk}", flush=True)
rv = pd.DataFrame(rv_rows)
rv.to_csv(os.path.join(OUT, "rv12.csv"), index=False)
bk = pd.DataFrame(blk_rows).groupby(["variant", "block"]).spellF1.mean().unstack(0)
bk.to_csv(os.path.join(OUT, "rv12_blocks.csv"))


def rv_summary(t):
    return pd.Series(dict(recall=t.hit.mean(), recall_bc=t.hit[t.bc_signal].mean(), recall_nobc=t.hit[~t.bc_signal].mean(),
                          iou_med=t.iou.median(), start_err_med=t.start_err.median(), end_err_med=t.end_err.median(),
                          start_le1s=(t.start_err <= 1).sum() / len(t), end_le1s=(t.end_err <= 1).sum() / len(t),
                          false_D_s=t.false_D_s.mean(), false_eps=t.false_eps.mean(), missed_s=t.missed_s.mean()))


summ = rv.groupby("variant").apply(rv_summary).loc[RV12_VARIANTS]
d = bk.sub(bk["v4"], axis=0)
summ["blk_spellF1_med"] = bk.median()
summ["blk_dF1_med"] = d.median()
summ["blk_wins"] = (d > 1e-9).sum()
summ["blk_losses"] = (d < -1e-9).sum()
summ["n_blocks"] = d.notna().sum()
for h in (1, 2):
    summ[f"recall_h{h}"] = rv[rv.half == h].groupby("variant").hit.mean()
with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
    print(summ.to_string())
summ.to_csv(os.path.join(OUT, "rv12_summary.csv"))

# ---------------------------------------------------------------- RV12b: target independent of p_dead
# RV12 above is circular for v4: v4's D does not use the ball (p_dead is a ball-free model), so hiding the
# ball barely changes v4 and v4 is its own ceiling. RV12b uses a target that does not come from p_dead:
# frames where the VISIBLE ball is out of the pitch (>= 0.5 s), which are dead ball by definition.
# Window hidden = the v4 D episode containing the out-of-pitch run (or the run itself) + real-gap margins.
print("\n=== RV12b: hide the ball around visible out-of-pitch runs; target = out-of-pitch frames are D ===")
bo = runs_at_least(bv & m4["ball_out"].astype(bool), FPS // 2) & dom
d_id = np.full(n, -1)
for i, (s, e) in enumerate(d_eps4):
    d_id[s:e] = i
bases = sorted({(d_eps4[d_id[s]] if d_id[s] >= 0 else (s, e)) for s, e in episodes(bo)})
bases = [(int(s), int(e)) for s, e in bases]
print(f"  out-of-pitch frames (ball visible, runs >= 0.5 s, domain): {bo.sum()} in {len(episodes(bo))} runs -> {len(bases)} windows; "
      f"v4 (unhidden) decodes {np.mean(pred4[bo] == 2):.1%} of them as D")
designs_b = []
for seed in SEEDS:
    rng = np.random.default_rng(100 + seed)
    pick = rng.integers(0, len(lead), len(bases))
    wins = []
    for i, (s, e) in enumerate(bases):
        a, b = periods[half[s]]
        wins.append((i, max(s - lead[pick[i]], a), min(e + tail[pick[i]], b)))
    groups = []
    for w in wins:
        for g in groups:
            if w[1] - g[-1][2] >= SEP:
                g.append(w)
                break
        else:
            groups.append([w])
    designs_b.append(groups)
RV12B_VARIANTS = ["v4"] + [k for k in BR4 if k.endswith("-gap")] + ["dil5-nb-all", "dil5-pos-all"]
b_rows = []
for vk in RV12B_VARIANTS:
    f = ALL[vk]
    for seed, groups in zip(SEEDS, designs_b):
        for g in groups:
            vis = bv.copy()
            for _, ws, we in g:
                vis[ws:we] = False
            ph = f(vis)
            for i, ws, we in g:
                sl = slice(ws, we)
                b_rows.append(dict(variant=vk, seed=seed, win=i, block=blk[bases[i][0]], half=half[bases[i][0]] + 1,
                                   n_out=int(bo[sl].sum()), out_D=int(np.sum(bo[sl] & (ph[sl] == 2))),
                                   win_s=(we - ws) / FPS, D_s=np.sum(ph[sl] == 2) / FPS, D4_s=np.sum(pred4[sl] == 2) / FPS,
                                   chg_vs_v4_s=np.sum(ph[sl] != pred4[sl]) / FPS))
    print(f"  done {vk}", flush=True)
rb = pd.DataFrame(b_rows)
rb.to_csv(os.path.join(OUT, "rv12b.csv"), index=False)
g = rb.groupby("variant")
sb = pd.DataFrame(dict(out_D_share=g.out_D.sum() / g.n_out.sum(), D_minus_v4unhidden_s_per_win=(g.D_s.sum() - g.D4_s.sum()) / g.size(),
                       changed_vs_v4unhidden_s_per_win=g.chg_vs_v4_s.mean(),
                       out_D_h1=rb[rb.half == 1].groupby("variant").out_D.sum() / rb[rb.half == 1].groupby("variant").n_out.sum(),
                       out_D_h2=rb[rb.half == 2].groupby("variant").out_D.sum() / rb[rb.half == 2].groupby("variant").n_out.sum())).loc[RV12B_VARIANTS]
pb = rb[rb.block >= 0].groupby(["variant", "block"]).apply(lambda t: t.out_D.sum() / max(t.n_out.sum(), 1)).unstack(0)
db = pb.sub(pb["v4"], axis=0)
sb["blk_wins"] = (db > 1e-9).sum()
sb["blk_losses"] = (db < -1e-9).sum()
sb["n_blocks"] = db.notna().sum()
with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
    print(sb.to_string())
sb.to_csv(os.path.join(OUT, "rv12b_summary.csv"))
print("\nseconds per run: done")
