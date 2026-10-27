"""Q9 + Q10: fill the ball gaps offline using the team AFTER the gap, and infer D inside the gaps.

Methods (all a priori, see gaplib.METHODS; nothing is tuned on the public window):
  (a)  exp-003 heuristic: hold the last clear control (nearest player < 1.5 m for >= 12 frames),
       D where the 3 s rolling mean player speed < 1.0 m/s.
  Q9   for each gap (missing-ball runs merged across < 1 s of visible ball), before-team = last
       clear control within 10 s before, after-team = first clear control within 10 s after (each
       side computed without crossing the gap). If they differ, put one change point inside the
       gap: (i) midpoint, (ii) start of the Q10 D (else midpoint), (iii) first frame with the
       3 s mean speed < 1.0 m/s (else midpoint); (iv) one side unknown -> the known side for the
       whole gap (only matters when the before side is unknown; the hold already covers the other).
  Q10  if the ball reappears with restart signs (exp-008), mark as D the slow stretch (3 s mean
       speed < 1.5 m/s) that reaches the last 3 s before reappearance, or from a strong whistle
       + 0.5 s to reappearance; dropped if < 2 s. Union with the global speed D.
  combo: Q10 + cut at the D start, else the speed rule, + (iv). Fixed before running anything.

Validation:
  1) public-window harness of exp-007 (19 donor visibility masks transplanted onto the window);
  2) full-match self-consistency (no GT): hide the ball in extra windows sampled from the real gap
     length distribution, compare each method on the masked ball against the same method on the
     real ball. Plus full-match sanity stats (possessions/min, mean duration, D share).

Only aggregate numbers are printed. Run from the repo root:
    uv run python scripts/explore/q9_q10_gap_fill.py
"""
from common import *  # noqa: F403
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
from gaplib import FPS, METHODS, MERGE, A, D, H, X, Features, find_gaps, predict  # noqa: E402
from whistle_detect import detect  # noqa: E402

BLOCK = HI - LO
KICKOFF_2ND = 113742
PLAY = [(HALVES[0][0], HALVES[0][1]), (KICKOFF_2ND, HALVES[1][1])]
SEEDS = range(5)
HIDE_FRAC = 0.20       # share of visible play frames hidden per seed
MARGIN = 2 * FPS       # visible margin kept around each hidden window

tr = atd.load()
gt = gt_codes()
ev = detect(25)
ev = ev[(ev.max_contrast >= 35) & (ev.max_harm >= 20) & (ev.dur_s >= 0.4)]  # "strong" (exp-006)
F = Features(tr, ev.frame.values)
N = F.N
bv = F.ball_vis
names = list(METHODS)


def spell_stats(p, segs):
    f = pm.fill_abstentions(p, segs)
    sp = pm.possession_spells(f, segs)
    n_play = sum(b - a for a, b in segs)
    dur = np.mean([b - a for a, b, _ in sp]) / FPS if sp else 0
    d_share = np.mean(np.concatenate([f[a:b] == D for a, b in segs]))
    return len(sp), len(sp) / (n_play / FPS / 60), dur, d_share


# ================================================================== 1) public-window harness
w = slice(LO, HI)
donors = [s for s in range(LO + BLOCK, HALVES[0][1] - BLOCK + 1, BLOCK)]
donors += [s for s in range(KICKOFF_2ND, HALVES[1][1] - BLOCK + 1, BLOCK)]
masks = []
for s in [None] + donors:
    vis = bv.copy()
    if s is not None:
        vis[w] &= bv[s:s + BLOCK]
    masks.append((vis, bv[s:s + BLOCK].mean() if s is not None else bv[w].mean()))

res = {k: [] for k in names}  # method -> [(spellF1, macroF1, n_spells, donor_vis)]
for vis, dvis in masks:
    for k in names:
        r = pm.evaluate(gt, predict(F, vis, [(LO, HI)], k))
        res[k].append((r["spell_f1_mean"], r["macro_f1"], r["n_pred_spells"], dvis))

print("=== 1) public-window harness: %d donor masks (window visibility %.3f -> mean %.3f) ==="
      % (len(donors), bv[w].mean(), np.mean([v[w].mean() for v, _ in masks[1:]])))
print("    spellF1 vs public GT (17 spells; 1 spell ~ 6 pts). Params a priori, NOT tuned here.")
bins = [("vis>=.75", lambda v: v >= 0.75), ("vis.50-.75", lambda v: (v >= 0.5) & (v < 0.75)),
        ("vis<.50", lambda v: v < 0.5)]
vv = np.array([d for _, d in masks[1:]])
print("    bins by donor visibility: " + ", ".join("%s n=%d" % (b, f(vv).sum()) for b, f in bins))
base = np.array(res[names[0]])[1:]
hdr = "%-26s %6s | %13s %13s %8s | %13s | %6s | %s" % (
    "method", "noinj", "sF1 mean±std", "Δ±sd(Δ)", "win/loss", "mF1 mean±std", "#sp", " ".join("%10s" % b for b, _ in bins))
print(hdr)
print("-" * len(hdr))
for k in names:
    arr = np.array(res[k])
    sp, mf, ns, v = arr[1:].T
    dlt = sp - base[:, 0]
    wl = "%d/%d" % ((dlt > 1e-9).sum(), (dlt < -1e-9).sum())
    pb = " ".join("%10.3f" % sp[f(v)].mean() for _, f in bins)
    print("%-26s %6.3f | %6.3f±%.3f %+6.3f±%.3f %8s | %6.3f±%.3f | %6.1f | %s" % (
        k, arr[0, 0], sp.mean(), sp.std(), dlt.mean(), dlt.std(), wl, mf.mean(), mf.std(), ns.mean(), pb))
print("    Δ = mean paired difference vs (a); win/loss = donors better/worse than (a) in spellF1.")

# ================================================================== 2) full-match self-consistency
play = np.zeros(N, bool)
for a, b in PLAY:
    play[a:b] = True
real_len = np.concatenate([[e - s for s, e in find_gaps(~bv[a:b])] for a, b in PLAY])
print("\n=== 2) full-match self-consistency (no GT; reference = same method on the real ball) ===")
print("    real gaps (merge<1s): n %d, median %.1f s, frac>10s %.2f, frac>30s %.2f; ball visible %.3f of play"
      % (len(real_len), np.median(real_len) / FPS, np.mean(real_len > 10 * FPS), np.mean(real_len > 30 * FPS),
         bv[play].mean()))

hide_masks = []
for seed in SEEDS:
    rng = np.random.RandomState(seed)
    vis = bv.copy()
    hidden = np.zeros(N, bool)
    wins, skipped = [], 0
    target = HIDE_FRAC * (bv & play).sum()
    while hidden.sum() < target and skipped < 2000:
        L = int(rng.choice(real_len))
        ok = vis & play
        cs = np.r_[0, np.cumsum(ok)]
        need = L + 2 * MARGIN
        starts = np.flatnonzero(cs[need:] - cs[:-need] == need)  # window [p, p+need) all visible
        if not len(starts):
            skipped += 1
            continue
        p = rng.choice(starts) + MARGIN
        vis[p:p + L] = False
        hidden[p:p + L] = True
        wins.append((p, p + L))
    hide_masks.append((vis, hidden, wins, skipped))
hl = np.array([e - s for _, _, ws, _ in hide_masks for s, e in ws])
print("    hidden windows: %d per seed (%d seeds), %.1f%% of visible play frames; length median %.1f s, "
      "frac>10s %.2f, frac>30s %.2f (long gaps under-sampled: %d draws did not fit)"
      % (len(hl) / len(SEEDS), len(SEEDS), 100 * HIDE_FRAC, np.median(hl) / FPS, np.mean(hl > 10 * FPS),
         np.mean(hl > 30 * FPS), sum(sk for *_, sk in hide_masks)))

LBINS = [(0, 5), (5, 10), (10, 30), (30, 1e9)]
print("    agreement inside hidden windows (frames), pooled over seeds; spellF1/macroF1 over all play frames")
hdr = "%-26s %6s %6s %6s %6s | %s | %13s %13s" % (
    "method", "agree", "team", "D pred", "D ref", " ".join("%7s" % ("team%s" % ("<%d" % b if a == 0 else "%d+" % a if b > 1e8 else "%d-%d" % (a, b))) for a, b in LBINS),
    "sF1 mean±std", "mF1 mean±std")
print(hdr)
print("-" * len(hdr))
refs = {k: predict(F, bv, PLAY, k) for k in names}
sf_base = None
for k in names:
    ref = refs[k]
    ref_f = pm.fill_abstentions(ref, PLAY)
    agree, team_ok, team_n, dp, dr, sf, mf = [], [], [], [], [], [], []
    by_bin = [[0, 0] for _ in LBINS]
    for vis, hidden, ws, _ in hide_masks:
        p = pm.fill_abstentions(predict(F, vis, PLAY, k), PLAY)
        ph, rh = p[hidden], ref_f[hidden]
        agree.append((ph == rh).mean())
        alive = (ph < D) & (rh < D)
        team_ok.append((ph[alive] == rh[alive]).sum()); team_n.append(alive.sum())
        dp.append((ph == D).mean()); dr.append((rh == D).mean())
        for s, e in ws:
            L = e - s
            bi = next(i for i, (a, b) in enumerate(LBINS) if a * FPS <= L < b * FPS)
            al = (p[s:e] < D) & (ref_f[s:e] < D)
            by_bin[bi][0] += (p[s:e][al] == ref_f[s:e][al]).sum(); by_bin[bi][1] += al.sum()
        sf.append(pm.spell_scores(ref_f, p, PLAY)["mean_f1"])
        mf.append(pm.macro_f1(pm.scored_confusion(pm.confusion(np.where(play, ref_f, X), np.where(play, p, X)))))
    sf = np.array(sf)
    sf_base = sf if sf_base is None else sf_base
    print("%-26s %6.3f %6.3f %6.3f %6.3f | %s | %6.3f±%.3f %6.3f±%.3f | %+.3f %d/%d" % (
        k, np.mean(agree), np.sum(team_ok) / np.sum(team_n), np.mean(dp), np.mean(dr),
        " ".join("%7.3f" % (b[0] / b[1] if b[1] else np.nan) for b in by_bin), np.mean(sf), np.std(sf),
        np.mean(mf), np.std(mf), (sf - sf_base).mean(), (sf > sf_base + 1e-9).sum(), (sf < sf_base - 1e-9).sum()))
print("    agree = 3-class frame agreement; team = agreement where both alive; D pred/ref = D share;"
      " last cols: paired sF1 Δ vs (a) and seeds better/worse.")

# diagnostics: where does the reference change team, for hidden windows whose masked before != after?
# and how often do the Q10 restart signs fire on hidden windows (live play) vs real gaps?
from gaplib import q10_dead, CTRL_DIST, CTRL_FRAMES, LOOK  # noqa: E402
ref = pm.fill_abstentions(refs[names[0]], PLAY)
loc = {"before s": 0, "inside": 0, "0-2 s after e": 0, ">2 s after e": 0, "never (<=10 s)": 0}
fire = n_win = 0
for vis, hidden, ws, _ in hide_masks:
    st = []
    predict(F, vis, PLAY, names[0], stats=st)
    for s, e in ws:
        seg = next((a, b) for a, b in PLAY if a <= s < b)
        n_win += 1
        fire += q10_dead(F, vis, s, e, *seg) is not None
        tb = ref[s - 1]
        if tb >= D:
            continue
        nxt = np.flatnonzero((ref[s:e + LOOK] < D) & (ref[s:e + LOOK] != tb))
        if not len(nxt):
            loc["never (<=10 s)"] += 1
        else:
            c = s + nxt[0]
            loc["inside" if c < e else "0-2 s after e" if c < e + 2 * FPS else ">2 s after e"] += 1
real_fire = sum(q10_dead(F, bv, s + a, e + a, a, b) is not None for a, b in PLAY for s, e in find_gaps(~bv[a:b]))
print("    Q10 D fires on %.2f of hidden (live-play) windows vs %.2f of real gaps" % (fire / n_win, real_fire / len(real_len)))
tot = sum(loc.values())
print("    reference (a, real ball): first team change after a hidden window starts: " +
      ", ".join("%s %.2f" % (k, v / tot) for k, v in loc.items()) + " (n=%d windows)" % tot)

# ================================================================== 3) full-match sanity (real ball)
print("\n=== 3) full-match sanity on the real ball (play frames: 1st half + 2nd half from kickoff) ===")
print("%-26s %7s %8s %9s %8s | %s" % ("method", "#poss", "poss/min", "mean dur", "D share", "gaps: diff/same/unk-before/unk-after, Q10 D"))
for k in names:
    st = []
    p = predict(F, bv, PLAY, k, stats=st)
    n, pmin, dur, dsh = spell_stats(p, PLAY)
    st = np.array(st, dtype=float)
    tb, ta = st[:, 1], st[:, 2]
    kn = (tb >= 0) & (ta >= 0)
    print("%-26s %7d %8.2f %8.1fs %8.3f | %d/%d/%d/%d, %d of %d gaps" % (
        k, n, pmin, dur, dsh, (kn & (tb != ta)).sum(), (kn & (tb == ta)).sum(), ((tb < 0) & (ta >= 0)).sum(),
        (ta < 0).sum(), st[:, 3].sum() if METHODS[k][0] or METHODS[k][1] in ("dstart", "dstart_speed") else 0, len(st)))
