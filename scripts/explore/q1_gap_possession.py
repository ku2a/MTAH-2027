"""Q1: what happens to possession inside a ball gap?

Is "hold the previous team through the gap" (what X does in spellF1, it forward-fills) a strong
baseline? For every gap of the ball inside the graded play (2nd half only after its kickoff):

1) pseudo-label of "clear control": the nearest player within R m of the ball for >= K consecutive
   frames -> that player's team (as exp-003 in heuristics.py); also a stricter variant.
2) team of the last clear control before the gap (within LOOK s) vs the first one after it
   -> same / different / unknown, by gap-length bin.
3) null: windows of the same length fully inside ball-VISIBLE play, same before/after question.
4) restart indicators at the reappearance and how they relate to a team change.
5) public GT window (understanding only): what the GT does inside the real gaps there.
6) "X-fill cost" proxy: share of gap frames lying in gaps whose before/after teams differ.

Only aggregate numbers are printed. Run from the repo root:
    uv run python scripts/explore/q1_gap_possession.py
"""
import warnings

from common import *  # noqa: F403
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
from whistle_detect import detect  # noqa: E402

FPS = 25
KICKOFF_2H = 113742
PLAY = [(HALVES[0][0], HALVES[0][1]), (KICKOFF_2H, HALVES[1][1])]  # graded, live-period frames
LOOK = 10 * FPS                                                   # lookback / lookahead
BINS = [0, 2, 5, 10, 30, 60, np.inf]                              # gap length bins (s)
BIN_NAMES = ["<2s", "2-5s", "5-10s", "10-30s", "30-60s", ">60s"]
UNK = -1

tr = atd.load(); gt = gt_codes()
N = tr.n_frames
bv = tr.balon_visible
in_play = np.zeros(N, bool)
seg_id = np.full(N, -1)
for i, (a, b) in enumerate(PLAY):
    in_play[a:b] = True; seg_id[a:b] = i
n_play = in_play.sum()

near = tr.mas_cercano_al_balon()
team_near = np.where(near >= 0, tr.equipo[np.clip(near, 0, None)], -1)
warnings.simplefilter("ignore", RuntimeWarning)  # nanmean of all-NaN slices -> NaN is fine
dist = tr.distancia_al_balon()
dmin = np.nanmin(np.where(np.isfinite(dist), dist, np.inf), 1)
speed = np.nanmean(tr.velocidad, 1)
vis_spd = np.isfinite(tr.velocidad)
stopped = np.where(vis_spd.sum(1) > 0,
                   ((tr.velocidad < 1.0) & vis_spd).sum(1) / np.maximum(vis_spd.sum(1), 1), np.nan)


# ------------------------------------------------------------------ pseudo-labels
def run_count(x, forward=True):
    """Length of the constant run of x ending (forward) / starting (backward) at each frame."""
    s = pd.Series(x if forward else x[::-1])
    c = s.groupby(s.ne(s.shift()).cumsum()).cumcount().values + 1
    return c if forward else c[::-1]


def control_labels(radius, k):
    """Causal and anticausal 'clear control' labels (team or -1).

    causal[f]  = team if the same team has been in control for >= k frames ending at f
    anticausal[f] = team if it stays in control for >= k frames starting at f
    The causal one answers "last control before t" and the anticausal one "first control after t"
    without leaking frames from the other side of t.
    """
    ctl = np.where((dmin < radius) & (team_near >= 0), team_near, -1)
    causal = np.where((ctl >= 0) & (run_count(ctl, True) >= k), ctl, -1)
    anti = np.where((ctl >= 0) & (run_count(ctl, False) >= k), ctl, -1)
    idx = np.arange(N)
    last_idx = np.maximum.accumulate(np.where(causal >= 0, idx, -1))
    nxt = np.where(anti >= 0, idx, N)
    next_idx = np.minimum.accumulate(nxt[::-1])[::-1]
    return ctl, causal, anti, last_idx, next_idx


def before_after(s, e, lab):
    """(team before frame s, team after frame e) for a window [s, e), UNK if none within LOOK."""
    _, causal, anti, last_idx, next_idx = lab
    sg = seg_id[s]
    lo, hi = PLAY[sg]
    j = last_idx[s - 1] if s - 1 >= 0 else -1
    tb = causal[j] if j >= max(s - LOOK, lo) else UNK
    j = next_idx[e] if e < N else N
    ta = anti[j] if j < min(e + LOOK, hi) else UNK
    return tb, ta


def outcome(tb, ta):
    return "unknown" if (tb == UNK or ta == UNK) else ("same" if tb == ta else "diff")


# ------------------------------------------------------------------ gaps
def find_gaps(merge):
    """Maximal missing-ball runs inside PLAY, merging gaps separated by < merge visible frames."""
    gaps = []
    for a, b in PLAY:
        m = ~bv[a:b]
        d = np.diff(np.r_[0, m.astype(int), 0])
        st, en = np.flatnonzero(d == 1) + a, np.flatnonzero(d == -1) + a
        cur = []
        for s, e in zip(st, en):
            if cur and s - cur[-1][1] < merge:
                cur[-1] = (cur[-1][0], e)
            else:
                cur.append((s, e))
        gaps += cur
    g = pd.DataFrame(gaps, columns=["s", "e"])
    g["len_s"] = (g.e - g.s) / FPS
    g["bin"] = pd.cut(g.len_s, BINS, labels=BIN_NAMES, right=False)
    # gaps touching the boundary of a graded period have no 'before' or 'after' by construction
    g["edge"] = g.s.isin([a for a, _ in PLAY]) | g.e.isin([b for _, b in PLAY])
    return g


def tabulate(g, title):
    print("\n" + title)
    print("  %-7s %5s %8s | %6s %6s %6s | %8s  %s" % ("bin", "gaps", "%play", "same", "diff", "unk",
                                                     "P(diff)", "frames: same/diff/unk %of bin"))
    for name in BIN_NAMES + ["ALL"]:
        sub = g if name == "ALL" else g[g.bin == name]
        if not len(sub):
            continue
        fr = (sub.e - sub.s)
        c = sub.out.value_counts()
        known = c.get("same", 0) + c.get("diff", 0)
        fshare = [fr[sub.out == o].sum() / fr.sum() for o in ("same", "diff", "unknown")]
        print("  %-7s %5d %7.1f%% | %6d %6d %6d | %8s  %s" % (
            name, len(sub), 100 * fr.sum() / n_play, c.get("same", 0), c.get("diff", 0),
            c.get("unknown", 0), "%.2f" % (c.get("diff", 0) / known) if known else "-",
            "/".join("%.2f" % x for x in fshare)))


def null_windows(g, lab, per_gap=30, seed=0):
    """For each gap, per_gap random windows of the same length fully inside ball-visible play."""
    rng = np.random.RandomState(seed)
    miss_cs = np.r_[0, np.cumsum(~bv | ~in_play)]
    rows = []
    for L, name in zip((g.e - g.s).values, g.bin.values):
        cand = []
        for a, b in PLAY:
            s = np.arange(a + LOOK, b - L - LOOK)
            if len(s):
                cand.append(s[miss_cs[s + L] - miss_cs[s] == 0])
        cand = np.concatenate(cand) if cand else np.array([], int)
        if not len(cand):
            rows.append((name, "no_window"))
            continue
        for s in rng.choice(cand, per_gap):
            rows.append((name, outcome(*before_after(s, s + L, lab))))
    return pd.DataFrame(rows, columns=["bin", "out"])


def change_rate(lab):
    """Team changes of the pseudo-label (between consecutive control runs) per minute of play."""
    ctl, causal = lab[0], lab[1]
    ends = np.flatnonzero((causal >= 0) & in_play)
    # one representative frame per control run: its causal frames are contiguous
    brk = np.r_[True, np.diff(ends) > 1]
    run_last = ends[np.r_[brk[1:], True]]
    run_first = ends[brk]
    teams = causal[run_last]
    ch_vis = ch_gap = n_vis = n_gap = 0
    miss_cs = np.r_[0, np.cumsum(~bv)]
    for i in range(1, len(teams)):
        a, b = run_last[i - 1] + 1, run_first[i]
        if seg_id[a - 1] != seg_id[b]:
            continue
        crosses_gap = miss_cs[b] - miss_cs[a] > 0
        if crosses_gap:
            n_gap += 1; ch_gap += teams[i] != teams[i - 1]
        else:
            n_vis += 1; ch_vis += teams[i] != teams[i - 1]
    vis_min = (bv & in_play).sum() / FPS / 60
    return len(teams), ch_vis, n_vis, ch_gap, n_gap, vis_min


# ------------------------------------------------------------------ restart indicators
def in_box(xm, ym, depth, half_width):
    return ((xm < depth) | (xm > 105.3 - depth)) & (np.abs(ym - 34.0) < half_width)


ev = detect(25)
ev = ev[(ev.max_contrast >= 35) & (ev.max_harm >= 20) & (ev.dur_s >= 0.4)]
strong_frames = np.sort(ev.frame.values)


def indicators(g):
    ball_m = tr.metros(tr.balon)
    out = {k: [] for k in ("ball_out_or_line", "corner_or_goal_area", "slow_3s", "stopped_3s",
                           "ball_static_1s", "strong_whistle")}
    for s, e in zip(g.s, g.e):
        if e >= N or not bv[e]:
            for k in out:
                out[k].append(np.nan)
            continue
        bx, by = tr.balon[e]
        xm, ym = ball_m[e]
        line = (bx < 0) | (bx > 1) | (by < 0) | (by > 1) | (xm < 2) | (xm > 103.3) | (ym < 2) | (ym > 66)
        corner = min(np.hypot(xm - cx, ym - cy) for cx in (0, 105.3) for cy in (0, 68)) < 3
        out["ball_out_or_line"].append(line)
        out["corner_or_goal_area"].append(corner or in_box(xm, ym, 5.5, 9.16))
        pre = slice(max(e - 3 * FPS, 0), e)
        out["slow_3s"].append(np.nanmean(speed[pre]) < 1.0)
        out["stopped_3s"].append(np.nanmean(stopped[pre]) >= 0.5)
        post = ball_m[e:e + FPS]
        post = post[np.isfinite(post[:, 0])]
        out["ball_static_1s"].append(np.hypot(*(post - post[0]).T).max() < 1.5 if len(post) >= 10 else np.nan)
        k = np.searchsorted(strong_frames, s - 2 * FPS)
        out["strong_whistle"].append(k < len(strong_frames) and strong_frames[k] < e)
    for k, v in out.items():
        g[k] = v
    g["any_restart"] = g[["ball_out_or_line", "corner_or_goal_area", "stopped_3s",
                          "ball_static_1s", "strong_whistle"]].fillna(False).astype(bool).any(axis=1)
    return g


# ------------------------------------------------------------------ main
VARIANTS = {"R1.5m_K12": (1.5, 12), "R1.0m_K25": (1.0, 25)}
labs = {name: control_labels(*rk) for name, rk in VARIANTS.items()}

print("play frames (1st half + 2nd half from kickoff): %d   ball visible %.1f%%" % (
    n_play, 100 * bv[in_play].mean()))
for name, lab in labs.items():
    nr, chv, nv, chg, ng, vmin = change_rate(lab)
    print("pseudo-label %s: control runs %d, coverage %.1f%% of play frames | consecutive-run team"
          " changes: across visible play %d/%d (%.2f) = %.2f/min of visible play; across a ball gap"
          " %d/%d (%.2f)" % (name, nr, 100 * ((lab[1] >= 0) & in_play).mean() / in_play.mean(),
                              chv, nv, chv / nv, chv / vmin, chg, ng, chg / ng))

g0 = find_gaps(0)
print("gap length histogram (s, merge 0): %s" % np.histogram(g0.len_s, [0, 1, 2, 3, 4, 5, 6, 8, 10])[0].tolist()
      + " for edges [0,1,2,3,4,5,6,8,10]")
vis_between = (g0.s.values[1:] - g0.e.values[:-1])[np.diff(seg_id[g0.s.values]) == 0]
print("visible stretches between consecutive gaps: n %d, length pct p5/p25/p50/p75 (s) %s, shortest %.1f s" % (
    len(vis_between), (np.percentile(vis_between, [5, 25, 50, 75]) / FPS).round(1).tolist(),
    vis_between.min() / FPS))
for merge in (12, 50, 125, 250):
    print("  merge<%3d frames: %d gaps" % (merge, len(find_gaps(merge))))

main = None
for merge in (0, 125):  # 0..12 give identical gaps: shortest visible stretch is 0.6 s
    for name, lab in labs.items():
        g = find_gaps(merge)
        g[["tb", "ta"]] = [before_after(s, e, lab) for s, e in zip(g.s, g.e)]
        g["out"] = [outcome(a, b) for a, b in zip(g.tb, g.ta)]
        g.loc[g.edge, "out"] = "unknown"
        tabulate(g, "=== gaps: merge<%d frames, pseudo-label %s (%d gaps, %.1f%% of play frames)" % (
            merge, name, len(g), 100 * (g.e - g.s).sum() / n_play))
        if merge == 0 and name == "R1.5m_K12":
            main = g
        if merge == 0:
            nl = null_windows(g, lab)
            print("  null (same-length windows inside VISIBLE play, 30 per gap):")
            for b in BIN_NAMES + ["ALL"]:
                sub = nl if b == "ALL" else nl[nl.bin == b]
                c = sub.out.value_counts()
                known = c.get("same", 0) + c.get("diff", 0)
                if len(sub):
                    print("    %-7s windows %5d  no-window %4d  unk %.2f  P(diff|known) %s" % (
                        b, len(sub), c.get("no_window", 0), c.get("unknown", 0) / max(len(sub) - c.get("no_window", 0), 1),
                        "%.2f" % (c.get("diff", 0) / known) if known else "-"))

# ------------------------------------------------------------------ X-fill cost
g = main
fr = g.e - g.s
print("\n=== X-fill cost proxy (merge 0, R1.5m_K12) ===")
print("  gap frames: %d (%.1f%% of play). In gaps with before!=after: %.1f%% of gap frames (%.1f%% of"
      " play); same: %.1f%%; unknown: %.1f%%" % (
          fr.sum(), 100 * fr.sum() / n_play, 100 * fr[g.out == "diff"].sum() / fr.sum(),
          100 * fr[g.out == "diff"].sum() / n_play, 100 * fr[g.out == "same"].sum() / fr.sum(),
          100 * fr[g.out == "unknown"].sum() / fr.sum()))
print("  unknown breakdown: before unknown %d, after unknown %d, both %d, edge gaps %d" % (
    ((g.tb == UNK) & (g.ta != UNK)).sum(), ((g.ta == UNK) & (g.tb != UNK)).sum(),
    ((g.tb == UNK) & (g.ta == UNK)).sum(), g.edge.sum()))

# ------------------------------------------------------------------ restart indicators
g = indicators(main)
ind_cols = ["ball_out_or_line", "corner_or_goal_area", "slow_3s", "stopped_3s", "ball_static_1s",
            "strong_whistle", "any_restart"]
print("\n=== restart indicators at reappearance (fraction of gaps per bin; merge 0, R1.5m_K12) ===")
print("  strong whistles in play: %d" % sum(in_play[f] for f in strong_frames if f < N))
print("  %-7s %5s " % ("bin", "gaps") + " ".join("%10s" % c[:10] for c in ind_cols))
for b in BIN_NAMES + ["ALL"]:
    sub = g if b == "ALL" else g[g.bin == b]
    print("  %-7s %5d " % (b, len(sub)) + " ".join(
        "%10.2f" % np.nanmean(sub[c].astype(float)) for c in ind_cols))
print("\n  P(diff | indicator) vs P(diff | not indicator), among gaps with known before/after:")
kn = g[g.out != "unknown"]
for c in ind_cols:
    v = kn[c]
    yes, no = kn[v == True], kn[v == False]  # noqa: E712
    print("    %-20s yes: %3d gaps P(diff) %s | no: %3d gaps P(diff) %s" % (
        c, len(yes), "%.2f" % (yes.out == "diff").mean() if len(yes) else "-",
        len(no), "%.2f" % (no.out == "diff").mean() if len(no) else "-"))
for lo_s in (0, 10):
    k2 = kn[kn.len_s >= lo_s]
    print("    gaps >= %2ds: any_restart yes %d (P(diff) %.2f) | no %d (P(diff) %.2f)" % (
        lo_s, k2.any_restart.sum(), (k2[k2.any_restart].out == "diff").mean(),
        (~k2.any_restart).sum(), (k2[~k2.any_restart].out == "diff").mean()))

# ------------------------------------------------------------------ public GT window
print("\n=== public GT window (understanding only; merge 0, R1.5m_K12) ===")
pg = g[(g.s >= LO) & (g.e <= HI)]
print("  gaps inside window: %d, frames %d (%.1f%% of window); lengths (s) p50 %.1f max %.1f" % (
    len(pg), (pg.e - pg.s).sum(), 100 * (pg.e - pg.s).sum() / (HI - LO),
    pg.len_s.median() if len(pg) else np.nan, pg.len_s.max() if len(pg) else np.nan))
n_chg = has_d = gt_same = gt_diff = 0
agree_b = agree_a = n_b = n_a = 0
gap_fr = hold_ok = after_ok = d_fr = 0
outcome_vs_gt = []
for _, r in pg.iterrows():
    seg = gt[r.s:r.e]
    n_chg += (np.diff(seg) != 0).sum() > 0
    has_d += (seg == 2).any()
    pre = gt[max(r.s - LOOK, LO):r.s]; post = gt[r.e:min(r.e + LOOK, HI)]
    tb_gt = next((c for c in pre[::-1] if c in (0, 1)), UNK)
    ta_gt = next((c for c in post if c in (0, 1)), UNK)
    if tb_gt != UNK and ta_gt != UNK:
        gt_same += tb_gt == ta_gt; gt_diff += tb_gt != ta_gt
    if r.tb != UNK:
        n_b += 1; agree_b += r.tb == gt[r.s - 1]
    if r.ta != UNK:
        n_a += 1; agree_a += r.ta == gt[r.e]
    outcome_vs_gt.append((r.out, outcome(tb_gt, ta_gt)))
    gap_fr += len(seg); d_fr += (seg == 2).sum()
    if r.tb != UNK:
        hold_ok += (seg == r.tb).sum()
    if r.ta != UNK:
        after_ok += (seg == r.ta).sum()
print("  gaps with >=1 GT label change inside: %d/%d; with some D inside: %d/%d; D frames %.1f%% of gap frames"
      % (n_chg, len(pg), has_d, len(pg), 100 * d_fr / max(gap_fr, 1)))
print("  GT team (last H/A before vs first H/A after, 10 s): same %d, diff %d" % (gt_same, gt_diff))
print("  pseudo 'before' == GT at gap start-1: %d/%d; pseudo 'after' == GT at reappearance: %d/%d" % (
    agree_b, n_b, agree_a, n_a))
print("  pseudo outcome vs GT outcome (pseudo, gt): %s" % pd.Series(outcome_vs_gt).value_counts().to_dict())
print("  gap frames where GT == pseudo-before team (hold): %.2f; == pseudo-after team: %.2f; D: %.2f" % (
    hold_ok / max(gap_fr, 1), after_ok / max(gap_fr, 1), d_fr / max(gap_fr, 1)))
