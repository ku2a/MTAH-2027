"""RV1 (exp-039): audit of the decisions taken with the 19-donor gap-injection harness. DIAGNOSTIC ONLY.

The harness (exp-007) scores the public-window GT under the ball-visibility pattern of other 5-min blocks.
Its donors are masks over the SAME 17 GT possessions, so a "19/0" can be one possession that flips in every
mask. For each audited pair (A -> B) this script measures, on the no-gap window and on every donor mask:
  1. spellF1 of A and B and the delta;
  2. which GT possessions (0..16) are matched at IoU >= 0.5 by A and by B, and how many flip;
  3. per GT possession, in how many donors it flips (gain / loss): are the same 1-2 possessions behind it?
  4. a possession-level paired bootstrap (resample the 17 GT possessions together with the predicted spells
     that fall in their cell) and an exact paired sign-flip permutation test, for the no-gap delta and the
     donor-mean delta.
It uses the public GT only to measure how fragile past decisions were; nothing is chosen with it.
Prints aggregates and possession indices only (no GT or tracking rows).

    OMP_NUM_THREADS=4 uv run python scripts/explore/rv01_harness_audit.py   # -> out/explore/rv01/
"""
import itertools
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
from rvlib import load_build  # noqa: E402
import make_submission as ms  # noqa: E402
from common import pm, gt_codes, LO, HI, HALVES  # noqa: E402
from featlib import KICKOFF_2H, BLOCK  # noqa: E402

OUT = os.path.join(ROOT, "out", "explore", "rv01")
EXP = os.path.join(ROOT, "out", "explore")
IOUS = pm.SPELL_IOUS
I50 = list(IOUS).index(0.5)
N_BOOT = 4000
SEED = 0
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------- masks
def donor_starts(end1, end2):
    """hmmlib.Ctx.masks() donor starts for a given end of each half."""
    d = list(range(LO + BLOCK, end1 - BLOCK + 1, BLOCK))
    d += list(range(KICKOFF_2H, end2 - BLOCK + 1, BLOCK))
    return d


def masks_for(bv, starts):
    out = [bv.copy()]
    for s in starts:
        v = bv.copy()
        v[LO:HI] &= bv[s:s + BLOCK]
        out.append(v)
    return out


# ---------------------------------------------------------------------------------------------- variants
def iso_oof(p, lab, n):
    """exp-032/035 out-of-fold isotonic calibration (same folds as hmmlib.Ctx)."""
    from sklearn.isotonic import IsotonicRegression
    nb = n // BLOCK + 1
    fold = (np.random.default_rng(0).permutation(nb) % 5)[np.arange(n) // BLOCK]
    trn, play = lab["train"].astype(bool), lab["play"].astype(bool)
    y = (lab["team"] == 1).astype(float)
    out = np.full(n, np.nan, np.float32)
    for k in range(5):
        fit = trn & (fold != k)
        te = play & (fold == k)
        r = IsotonicRegression(out_of_bounds="clip", y_min=1e-3, y_max=1 - 1e-3).fit(p[fit], y[fit])
        out[te] = r.predict(p[te])
    return out


def poe(p_ball, p_free, prior):
    return ms._sigmoid(ms._logit(p_ball) + ms._logit(p_free) - ms._logit(prior))


def build_variants(m):
    """name -> fn(vis) -> prediction. Inputs reproduce each experiment's own variant."""
    lab, n = m["lab"], len(m["bv"])
    V = {"v4": lambda v: ms.decode(m, v)}
    V["v3"] = lambda v, mm=dict(m, p_vis=m["p_both"]): ms.decode(mm, v)
    for name, f in (("T7_future", "p_free_T7_future.npy"), ("T8_camera", "p_free_T8_camera.npy")):
        pf = np.load(os.path.join(EXP, "exp031", f))
        mm = dict(m, p_free=pf, p_vis=poe(m["p_ball"], pf, m["prior"]), temp=0.85)
        V[name] = lambda v, mm=mm: ms.decode(mm, v)
    z = np.load(os.path.join(EXP, "exp030", "cache_build_offall.npz"))
    m_off = dict(periods=[tuple(int(x) for x in p) for p in z["periods"]], p_free=z["p_free"],
                 p_vis=z["p_vis"], p_dead=z["p_dead"], ball_out=z["ball_out"], temp=float(z["temp"]),
                 prior=float(z["prior"]))
    log(f"offall: periods {m_off['periods']} temp {m_off['temp']}")
    V["offall"] = lambda v: ms.decode(m_off, v)
    m_iso = dict(m, p_vis=iso_oof(m["p_vis"], lab, n), p_free=iso_oof(m["p_free"], lab, n), temp=0.85)
    V["T5_iso"] = lambda v: ms.decode(m_iso, v)
    pf7 = np.load(os.path.join(EXP, "exp031", "p_free_T7_future.npy"))
    pv7 = poe(m["p_ball"], pf7, m["prior"])
    m_combo = dict(m, p_vis=iso_oof(pv7, lab, n), p_free=iso_oof(pf7, lab, n), temp=0.85)
    V["T5_iso+T7"] = lambda v: ms.decode(m_combo, v)
    # exp-036 HSMM (priors from the 3 Metrica matches, decoder copied from the exp-036 harness)
    from exp036_hsmm_harness import metrica_priors, decode as hsmm_decode
    from hsmm import hsmm3
    prior_ln = metrica_priors()["lognormal"]
    m_h = dict(m, ctx=SimpleNamespace(prior=m["prior"]))
    for w in (1.0, 4.0):
        V[f"HSMM_w{w:g}"] = lambda v, w=w: hsmm_decode(m_h, v, hsmm3, prior=prior_ln, w=w)
    return V


# (id, decision, A, B, reported harness delta, reported W/L, verdict taken at the time)
PAIRS = [
    ("exp-028", "v3 -> v4 (ball+free)", "v3", "v4", +0.006, "8/2", "adopted (v4)"),
    ("exp-030", "v4 -> offall (official periods)", "v4", "offall", +0.018, "14/6", "candidate"),
    ("exp-031", "v4 -> T7 future P_free", "v4", "T7_future", +0.016, "12/3", "candidate"),
    ("exp-031", "v4 -> T8 camera", "v4", "T8_camera", -0.024, "0/19", "discarded"),
    ("exp-032", "v4 -> T5 isotonic", "v4", "T5_iso", +0.063, "19/0", "candidate (harness only)"),
    ("exp-035", "T5_iso -> T5_iso+T7", "T5_iso", "T5_iso+T7", +0.015, "17/0", "conditional candidate"),
    ("exp-036", "v4 -> HSMM w=4", "v4", "HSMM_w4", -0.072, "0/20", "discarded"),
    ("exp-036", "v4 -> HSMM w=1", "v4", "HSMM_w1", -0.012, "0/11", "discarded"),
]
REPORTED_ONLY = [
    ("exp-029", "v4 -> v5 mid labels", -0.124, "0/20", "discarded",
     "no cache; exp-029 reports 13/17 vs 9/17 matched at IoU>=0.5 on the no-gap window (-4 possessions)"),
    ("exp-037", "v4 -> T12 segment weights", +0.001, "10/5", "neutral, not adopted",
     "no BAR-ATH cache of the retrained P_free/P_ball"),
]


# ---------------------------------------------------------------------------------------------- stats
class Window:
    def __init__(self, gt):
        self.gt = gt
        self.runs = pm.valid_runs(gt)
        self.gsp = pm.possession_spells(gt, self.runs)
        self.n = len(self.gsp)
        # cell of each GT possession: boundaries at the midpoint between consecutive GT possessions
        mids = [(self.gsp[i][1] + self.gsp[i + 1][0]) / 2 for i in range(self.n - 1)]
        self.bounds = np.array(mids)

    def score(self, pred):
        """flags (n_iou, n_gt), predicted spells per GT cell (n_gt,), total predicted spells, spellF1."""
        f = pm.fill_abstentions(pred.copy(), self.runs)
        psp = pm.possession_spells(f, self.runs)
        ov = pm.spell_overlaps(self.gsp, psp)
        flags = np.vstack([pm.matched_gt_flags(ov, self.n, t) for t in IOUS])
        cell = np.searchsorted(self.bounds, [(a + b) / 2 for a, b, _ in psp]) if psp else np.array([], int)
        npc = np.bincount(cell, minlength=self.n)
        sf1 = pm.spell_scores(self.gt, f, self.runs)["mean_f1"]
        return flags, npc, len(psp), sf1


def f1_from(tp, npred, n_gt):
    fp = np.maximum(npred - tp, 0)
    fn = n_gt - tp
    den = 2 * tp + fp + fn
    return np.where(tp > 0, 2 * tp / np.maximum(den, 1), 0.0)


def mean_f1(flags, npc, W):
    """flags (M, T, K) bool, npc (M, K), W (D, K) possession weights -> spellF1 (D, M)."""
    tp = np.einsum("dk,mtk->dmt", W, flags.astype(float))
    npred = np.einsum("dk,mk->dm", W, npc.astype(float))[:, :, None]
    n_gt = W.sum(1)[:, None, None]
    return f1_from(tp, npred, n_gt).mean(2)


def bootstrap(fa, fb, na, nb, n_draws=N_BOOT, seed=SEED):
    """Paired possession bootstrap: deltas (no-gap, donor mean) per draw, same picks for A, B and all masks."""
    K = fa.shape[2]
    rng = np.random.RandomState(seed)
    picks = rng.randint(0, K, (n_draws, K))
    W = np.zeros((n_draws, K))
    np.add.at(W, (np.repeat(np.arange(n_draws), K), picks.ravel()), 1)
    d = mean_f1(fb, nb, W) - mean_f1(fa, na, W)
    return d[:, 0], d[:, 1:].mean(1)


def sign_flip(fa, fb, na, nb):
    """Exact paired permutation: swap A/B inside any subset of the possessions where they differ.
    Returns (k differing possessions, p no-gap, p donor mean), two-sided."""
    fa, fb, na, nb = (x.astype(np.int64) for x in (fa, fb, na, nb))
    K = fa.shape[2]
    diff = np.flatnonzero((fa != fb).any((0, 1)) | (na != nb).any(0))
    k = len(diff)
    if k == 0:
        return 0, 1.0, 1.0
    if k > 20:
        raise RuntimeError(f"too many differing possessions for an exact test: {k}")
    S = np.array(list(itertools.product((0, 1), repeat=k)), float)  # (2^k, k)
    D_f = (fb - fa).astype(float)[:, :, diff]  # (M, T, k)
    D_n = (nb - na).astype(float)[:, diff]  # (M, k)
    tpa = fa.sum(2)[None] + np.einsum("sk,mtk->smt", S, D_f)
    tpb = fb.sum(2)[None] - np.einsum("sk,mtk->smt", S, D_f)
    npa = na.sum(1)[None, :, None] + np.einsum("sk,mk->sm", S, D_n)[:, :, None]
    npb = nb.sum(1)[None, :, None] - np.einsum("sk,mk->sm", S, D_n)[:, :, None]
    d = f1_from(tpb, npb, K).mean(2) - f1_from(tpa, npa, K).mean(2)  # (2^k, M)
    obs = d[0]
    p0 = float(np.mean(np.abs(d[:, 0]) >= abs(obs[0]) - 1e-12))
    dm = d[:, 1:].mean(1)
    p1 = float(np.mean(np.abs(dm) >= abs(dm[0]) - 1e-12))
    return k, p0, p1


def drivers(fa, fb):
    """Per GT possession, donors (masks 1..) where it is gained / lost by B at IoU 0.5."""
    a, b = fa[1:, I50], fb[1:, I50]
    gain = (b & ~a).sum(0)
    loss = (a & ~b).sum(0)
    return gain, loss


def main():
    os.makedirs(OUT, exist_ok=True)
    m = load_build("v4")
    bv = m["bv"].astype(bool)
    gt = gt_codes()
    win = Window(gt)
    log(f"public window: {win.n} GT possessions; v4 periods {m['periods']}")
    # donor sets: hmmlib with the official halves (19 donors; exp-032/035) and with the detected periods
    # (20 donors; scripts that call ms.build first, which patches featlib.HALVES: exp-028/030/036)
    st19 = donor_starts(HALVES[0][1], HALVES[1][1])
    st20 = donor_starts(m["periods"][0][1], m["periods"][1][1])
    assert set(st19) <= set(st20)
    log(f"donors: {len(st19)} with official halves, {len(st20)} with detected periods")
    masks = masks_for(bv, st20)
    idx19 = [0] + [1 + st20.index(s) for s in st19]
    vis_share = [float(v[LO:HI].mean()) for v in masks]
    log(f"window ball-visible share: no-gap {vis_share[0]:.3f}, donors mean {np.mean(vis_share[1:]):.3f}")

    V = build_variants(m)
    ref = pm.label_codes(pm.read_label_csv(os.path.join(ROOT, "out", "submission", "submission_v4.csv")))
    assert np.array_equal(V["v4"](bv), ref), "v4 decode != submission_v4.csv"
    log("v4 decode(real ball) == submission_v4.csv: True")

    cache = os.path.join(OUT, "scores.npz")
    S = dict(np.load(cache)) if os.path.exists(cache) else {}
    for name, fn in V.items():
        if f"{name}_flags" in S:
            continue
        res = [win.score(fn(v)) for v in masks]
        S[f"{name}_flags"] = np.array([r[0] for r in res])
        S[f"{name}_npc"] = np.array([r[1] for r in res])
        S[f"{name}_npred"] = np.array([r[2] for r in res])
        S[f"{name}_sf1"] = np.array([r[3] for r in res])
        np.savez(cache, **S)
        log(f"{name:<11} no-gap {S[name + '_sf1'][0]:.3f}  donors(20) {S[name + '_sf1'][1:].mean():.3f}  "
            f"donors(19) {S[name + '_sf1'][idx19[1:]].mean():.3f}  spells {S[name + '_npred'][1:].mean():.1f}")

    # sanity: the cell-based F1 reproduces the official spellF1 exactly with unit weights
    for name in V:
        f1 = mean_f1(S[f"{name}_flags"], S[f"{name}_npc"], np.ones((1, win.n)))[0]
        assert np.allclose(f1, S[f"{name}_sf1"]), name

    rows = []
    flip_rows = []
    for eid, desc, A, B, rep_d, rep_wl, verdict in PAIRS:
        print(f"\n=== {eid}  {desc}   (reported {rep_d:+.3f}, {rep_wl}; {verdict})")
        for dset, ii in (("20", list(range(len(masks)))), ("19", idx19)):
            fa, fb = S[f"{A}_flags"][ii], S[f"{B}_flags"][ii]
            na, nb = S[f"{A}_npc"][ii], S[f"{B}_npc"][ii]
            sa, sb = S[f"{A}_sf1"][ii], S[f"{B}_sf1"][ii]
            d = sb - sa
            w, l_ = int((d[1:] > 1e-12).sum()), int((d[1:] < -1e-12).sum())
            dtp50 = fb[:, I50].sum(1).astype(int) - fa[:, I50].sum(1).astype(int)
            dtp_all = (fb.sum(2) - fa.sum(2)).mean(1)  # mean over IoU thresholds
            dnp = S[f"{B}_npred"][ii] - S[f"{A}_npred"][ii]
            nflip50 = (fa[:, I50] != fb[:, I50]).sum(1)
            gain, loss = drivers(fa, fb)
            net = gain - loss
            tot = np.abs(net).sum()
            order = np.argsort(-np.abs(net), kind="stable")
            cum = np.cumsum(np.abs(net[order]))
            n_drv = int(np.searchsorted(cum, 0.8 * tot - 1e-9) + 1) if tot else 0
            top2 = set(order[:2].tolist())
            fl_don = [set(np.flatnonzero(fa[j, I50] != fb[j, I50]).tolist()) for j in range(1, len(ii))]
            with_flip = [s for s in fl_don if s]
            in_top2 = sum(s <= top2 for s in with_flip)
            no_flip_but_delta = int(sum((not fl_don[j]) and abs(d[1 + j]) > 1e-12 for j in range(len(fl_don))))
            b0, bm = bootstrap(fa, fb, na, nb)
            k, p0, pm_ = sign_flip(fa, fb, na, nb)
            ci0 = np.percentile(b0, [2.5, 97.5])
            cim = np.percentile(bm, [2.5, 97.5])
            survives = bool((cim[0] > 0 or cim[1] < 0) and pm_ < 0.05)
            print(f"  [{dset} donors] A {sa[0]:.3f}/{sa[1:].mean():.3f}  B {sb[0]:.3f}/{sb[1:].mean():.3f}  "
                  f"Δ no-gap {d[0]:+.3f}  Δ donors {d[1:].mean():+.3f}  W/L {w}/{l_}")
            print(f"     no-gap: ΔTP@0.5 {dtp50[0]:+d}  flips@0.5 {nflip50[0]}  ΔTP mean-IoU {dtp_all[0]:+.1f}  "
                  f"Δspells {dnp[0]:+d}  (A matched@0.5 {int(fa[0, I50].sum())}/{win.n}, "
                  f"B {int(fb[0, I50].sum())}/{win.n})")
            print(f"     no-gap flips@0.5: gained {np.flatnonzero(fb[0, I50] & ~fa[0, I50]).tolist()} "
                  f"lost {np.flatnonzero(fa[0, I50] & ~fb[0, I50]).tolist()}")
            print(f"     donors: ΔTP@0.5 mean {dtp50[1:].mean():+.2f} (range {dtp50[1:].min():+d}..{dtp50[1:].max():+d})"
                  f"  flips@0.5 mean {nflip50[1:].mean():.2f}  Δspells mean {dnp[1:].mean():+.2f}")
            print(f"     per-possession donors gained/lost @0.5: "
                  + " ".join(f"#{i}:+{gain[i]}/-{loss[i]}" for i in range(win.n) if gain[i] or loss[i]))
            print(f"     drivers: {n_drv} possession(s) explain 80% of |net| flips (top: "
                  f"{[int(i) for i in order[:max(n_drv, 2)] if net[i]]}); donors with a flip {len(with_flip)}/"
                  f"{len(fl_don)}, all flips within top-2 in {in_top2}; Δ≠0 with no flip@0.5 in {no_flip_but_delta}")
            print(f"     bootstrap ({N_BOOT}, possessions + their predicted spells): no-gap CI95 "
                  f"[{ci0[0]:+.3f}, {ci0[1]:+.3f}] P(Δ>0) {np.mean(b0 > 0):.2f} | donor-mean CI95 "
                  f"[{cim[0]:+.3f}, {cim[1]:+.3f}] P(Δ>0) {np.mean(bm > 0):.2f}")
            print(f"     exact sign-flip over {k} differing possession(s): p no-gap {p0:.3f}  p donor-mean {pm_:.3f}"
                  f"  -> survives: {'yes' if survives else 'no'}")
            for i in range(win.n):
                flip_rows.append(dict(exp=eid, A=A, B=B, donors=dset, gt_poss=i, donors_gained=int(gain[i]),
                                      donors_lost=int(loss[i]), nogap_A=int(fa[0, I50, i]), nogap_B=int(fb[0, I50, i])))
            rows.append(dict(
                exp=eid, decision=desc, A=A, B=B, verdict=verdict, donors=dset,
                reported_delta=rep_d, reported_wl=rep_wl,
                delta_nogap=round(float(d[0]), 4), delta_donors=round(float(d[1:].mean()), 4), wl=f"{w}/{l_}",
                dtp50_nogap=int(dtp50[0]), flips50_nogap=int(nflip50[0]), dspells_nogap=int(dnp[0]),
                dtp50_donors_mean=round(float(dtp50[1:].mean()), 2), flips50_donors_mean=round(float(nflip50[1:].mean()), 2),
                n_drivers80=n_drv, top_drivers=" ".join(str(int(i)) for i in order[:max(n_drv, 2)] if net[i]),
                donors_with_flip=len(with_flip), donors_flips_in_top2=in_top2, donors_delta_without_flip=no_flip_but_delta,
                n_diff_poss=k, ci_nogap_lo=round(float(ci0[0]), 4), ci_nogap_hi=round(float(ci0[1]), 4),
                ci_donors_lo=round(float(cim[0]), 4), ci_donors_hi=round(float(cim[1]), 4),
                p_perm_nogap=round(p0, 4), p_perm_donors=round(pm_, 4), survives=survives))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "audit.csv"), index=False)
    pd.DataFrame(flip_rows).to_csv(os.path.join(OUT, "flips_per_possession.csv"), index=False)

    print("\n=== Summary (diagnostic; does NOT decide). Donor set = the one each experiment used.")
    use = {"exp-028": "20", "exp-030": "20", "exp-031": "19", "exp-032": "19", "exp-035": "19", "exp-036": "20"}
    print(f"{'exp':<8} {'decision':<34} {'reported':>14} {'recomputed':>16} {'ΔTP@.5 0gap':>11} "
          f"{'ΔTP@.5 don':>10} {'drivers':>8} {'CI95 donor-mean Δ':>20} {'p perm':>7} survives")
    for r in rows:
        if r["donors"] != use[r["exp"]]:
            continue
        print(f"{r['exp']:<8} {r['decision']:<34} {r['reported_delta']:+.3f} {r['reported_wl']:>6} "
              f"{r['delta_donors']:+.3f} {r['wl']:>6}({r['donors']}) {r['dtp50_nogap']:>+11d} "
              f"{r['dtp50_donors_mean']:>+10.2f} {r['n_drivers80']:>4} [{r['top_drivers']}] "
              f"[{r['ci_donors_lo']:+.3f},{r['ci_donors_hi']:+.3f}] {r['p_perm_donors']:7.3f} "
              f"{'yes' if r['survives'] else 'no'}")
    for eid, desc, d, wl, verdict, why in REPORTED_ONLY:
        print(f"{eid:<8} {desc:<34} {d:+.3f} {wl:>6}   not recomputed: {why}")


if __name__ == "__main__":
    main()
