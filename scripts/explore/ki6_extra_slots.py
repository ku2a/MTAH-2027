"""KI6: what are the extra slots when a team has more than 11 slots on the pitch, and how accurate is
method A imputation on BAR-ATH compared with degraded DFL?

Part 1 (BAR-ATH, play frames, per team t, n_slots(t) = slots of t visible in the frame):
  1 cross-team mislabel: distribution of the other team's count in frames with home > 11 (and away > 11);
    share of those frames where the other team has < 11; total (home + away) count vs all play frames.
  2 ghosts: slot of the team with speed < 0.3 m/s for >= 2 s while the team median speed > 1.5 m/s
    (speed from positions smoothed over ~0.4 s); frozen slot = exactly constant position for >= 1 s.
  3 off-pitch: slot beyond 1 m outside the lines, or within 2 m of a touchline.
  4 young: slot whose presence segment started < 2 s ago (not at a half start), or ends within 2 s
    (not at a half end).
  5 attribution of each team-frame with count > 11, first matching cause in the order
    mislabel, ghost, off-pitch, young/dying overlap, unexplained; base rates on all play team-frames.
  Unit of analysis: team-frame (a frame where both teams are > 11 counts twice).

Part 2 (self-supervised imputation error, method A of ki2_impute, no learning, no human labels):
  BAR-ATH: stretches of 2, 5, 10, 20 s of one slot, visible at both ends and inside the stretch, are
    hidden (seed 0, >= 2000 per length, in batches of 250 hidden stretches per array so that each batch
    has its own context); the imputer sees the rest of the data only; error vs the hidden tracker
    position.
  DFL: the same procedure on the degraded array of exp068 (seed 1000 + i, via ki2_impute.degrade), the
    "truth" being the degraded value; 2002 stretches per length in total (286 per match, rng seed i).

Percentiles are suppressed (NaN) for groups with fewer than 20 items. Only aggregates are printed.

    OMP_NUM_THREADS=2 systemd-run --user --scope -q -p MemoryMax=1500M -p MemorySwapMax=0 \
        uv run python scripts/explore/ki6_extra_slots.py
"""
import math
import os
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dfl_lib  # noqa: E402
import ki2_impute as k2  # noqa: E402
from ki0_barath_id_continuity import load_barath, MIN_N  # noqa: E402
from mtah_2027 import atd  # noqa: E402

FPS = 25
MAX_PLAYERS = 11
HALF_SMOOTH = 5            # frames: centred 11-frame window (~0.44 s) for the speed
SLOW_MS = 0.3
FAST_MS = 1.5
SLOW_RUN = 2 * FPS         # frames of slow motion needed for a ghost
FROZEN_STEPS = 24          # 24 identical steps = 25 identical frames = 1 s
YOUNG = 2 * FPS
EDGE = 10 * FPS            # births/deaths within 10 s of a half boundary are kick-off / stoppage artefacts
BEYOND_M = 1.0
TOUCH_M = 2.0
CAUSES = ["mislabel", "ghost", "offpitch", "young", "unexplained"]
LENS_S = (2, 5, 10, 20)
N_BIN = 2000
N_DFL_PER_MATCH = math.ceil(N_BIN / 7)
BATCH = 250
OUT = os.path.join(ROOT, "out", "explore", "ki6")
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def q3(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < MIN_N:
        return {5: np.nan, 50: np.nan, 95: np.nan}
    return {q: float(np.percentile(x, q)) for q in (5, 50, 95)}


def share(mask, n_min=MIN_N):
    """Percentage of True in mask, NaN if fewer than n_min items."""
    n = len(mask)
    return 100.0 * float(np.mean(mask)) if n >= n_min else np.nan


def long_run_mask(M, L):
    """M (N, S) bool. True where the frame belongs to a run of >= L consecutive True frames (per column)."""
    N = M.shape[0]
    idx = np.arange(N)[:, None]
    fwd = idx - np.maximum.accumulate(np.where(M, -1, idx), axis=0)
    Mr = M[::-1]
    idr = np.arange(N)[:, None]
    bwd = (idr - np.maximum.accumulate(np.where(Mr, -1, idr), axis=0))[::-1]
    return M & (fwd + bwd - 1 >= L)


def run_edges(per):
    """Per frame: first and last frame of its run of equal `per` values, and the run id."""
    N = len(per)
    change = np.r_[True, per[1:] != per[:-1]]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], N] - 1
    rid = np.cumsum(change) - 1
    return starts[rid].astype(np.int64), ends[rid].astype(np.int64), rid


# ============================================================================ part 1
def part1(xy, team, pid, rows):
    N, S, _ = xy.shape
    idx = np.arange(N)[:, None]
    vis = np.isfinite(xy[..., 0])
    play = pid >= 0
    pst, pen, _ = run_edges(pid)
    tm = [team == 0, team == 1]
    cnt = np.stack([vis[:, tm[0]].sum(1), vis[:, tm[1]].sum(1)], 1)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # speed from positions smoothed over a centred ~0.4 s window
        Z = np.where(vis[..., None], xy, 0.0)
        cs = np.zeros((N + 1, S, 2))
        cs[1:] = np.cumsum(Z, 0)
        cv = np.zeros((N + 1, S))
        cv[1:] = np.cumsum(vis, 0)
        t = np.arange(N)
        lo = np.clip(t - HALF_SMOOTH, 0, N)
        hi = np.clip(t + HALF_SMOOTH + 1, 0, N)
        n = cv[hi] - cv[lo]
        sm = (cs[hi] - cs[lo]) / np.maximum(n, 1)[..., None]
        sm[n < 3] = np.nan
        del Z, cs, cv
        v = np.full((N, S), np.nan)
        d = sm[2:] - sm[:-2]
        v[1:-1] = np.hypot(d[..., 0], d[..., 1]) * FPS / 2
        del d, sm
        med = np.full((N, 2), np.nan)
        for tt in (0, 1):
            med[:, tt] = np.nanmedian(np.where(tm[tt][None, :], v, np.nan), axis=1)
        med_slot = med[:, team]
        slow = vis & np.isfinite(v) & (v < SLOW_MS) & (med_slot > FAST_MS)
        slow_run = long_run_mask(slow, SLOW_RUN)
        del v, med_slot, slow

        # frozen: identical position on consecutive frames for >= 1 s
        eq = np.zeros((N, S), bool)
        eq[1:] = vis[1:] & vis[:-1] & np.all(xy[1:] == xy[:-1], axis=-1)
        frozen = long_run_mask(eq, FROZEN_STEPS)
        del eq
        ghost = slow_run | frozen

        x, y = xy[..., 0], xy[..., 1]
        L_P, W_P = float(atd.CAMPO[0]), float(atd.CAMPO[1])
        beyond = vis & ((x < -BEYOND_M) | (x > L_P + BEYOND_M) | (y < -BEYOND_M) | (y > W_P + BEYOND_M))
        touch = vis & ((y < TOUCH_M) | (y > W_P - TOUCH_M))
        off = beyond | touch

        # presence segments: age since birth and time to death
        prev = np.zeros_like(vis)
        prev[1:] = vis[:-1]
        nxt = np.zeros_like(vis)
        nxt[:-1] = vis[1:]
        s_start = np.maximum.accumulate(np.where(vis & ~prev, idx, -1), axis=0)
        s_end = np.minimum.accumulate(np.where(vis & ~nxt, idx, N)[::-1], axis=0)[::-1]
        age = idx - s_start
        rem = s_end - idx
        birth_away = (s_start - pst[:, None]) >= EDGE
        death_away = (pen[:, None] - s_end) >= EDGE
        young_b = vis & (age < YOUNG) & birth_away
        young_d = vis & (rem <= YOUNG) & death_away
        young = young_b | young_d

    def any_t(M, tt):
        return M[:, tm[tt]].any(1)

    def sum_t(M, tt):
        return M[:, tm[tt]].sum(1)

    recs = []
    for tt in (0, 1):
        own, oth = cnt[:, tt], cnt[:, 1 - tt]
        gh = any_t(ghost, tt)
        mis = oth < MAX_PLAYERS
        of = any_t(off, tt)
        yg = any_t(young, tt)
        cause = np.select([mis, gh, of, yg], [0, 1, 2, 3], default=4)
        recs.append(dict(
            lab=np.full(N, tt), own=own, oth=oth, mis=mis, ghost=gh, slow=any_t(slow_run, tt),
            frozen=any_t(frozen, tt), gcnt=sum_t(ghost, tt), off=of, beyond=any_t(beyond, tt),
            touch=any_t(touch, tt), young=yg, young_b=any_t(young_b, tt), young_d=any_t(young_d, tt),
            cause=cause))
    R = {k: np.concatenate([r[k][play] for r in recs]) for k in recs[0]}
    cp = cnt[play]
    tot = cp.sum(1)
    log(f"part 1: {int(play.sum())} play frames, {int(np.sum(cp[:, 0] > 11))} home>11 frames, "
        f"{int(np.sum(cp[:, 1] > 11))} away>11 frames")

    def add(metric, group, key, value, n):
        rows.append(dict(part="1", metric=metric, group=group, key=key, value=value, n=n))

    # --- 1 mislabel: other team count in frames where one team is > 11
    for name, hi_col, other_col in (("home>11", 0, 1), ("away>11", 1, 0), ("home<=11", 0, 1),
                                    ("away<=11", 1, 0)):
        m = (cp[:, hi_col] > 11) if ">" in name else (cp[:, hi_col] <= 11)
        o = cp[m, other_col]
        add("other_team_count_pct", name, "frames", 100.0, int(m.sum()))
        for q, v in q3(o).items():
            add("other_team_count_pct", name, f"p{q}", v, int(m.sum()))
        add("other_team_count_pct", name, "other<11 %", share(o < 11, 1) if m.sum() >= MIN_N else np.nan,
            int(m.sum()))
        add("other_team_count_pct", name, "other==11 %", share(o == 11, 1) if m.sum() >= MIN_N else np.nan,
            int(m.sum()))
        add("other_team_count_pct", name, "other>11 %", share(o > 11, 1) if m.sum() >= MIN_N else np.nan,
            int(m.sum()))
        for lab, sel in (("<=10", o <= 10), ("11", o == 11), ("12", o == 12), ("13", o == 13),
                         (">=14", o >= 14)):
            add("other_team_count_hist_pct", name, lab, share(sel), int(m.sum()))
        add("total_count_pct", name, "total p5", q3(tot[m])[5], int(m.sum()))
        add("total_count_pct", name, "total p50", q3(tot[m])[50], int(m.sum()))
        add("total_count_pct", name, "total p95", q3(tot[m])[95], int(m.sum()))
        add("total_count_pct", name, "total mean", float(tot[m].mean()) if m.sum() >= MIN_N else np.nan,
            int(m.sum()))
        add("total_count_pct", name, "total>=23 %", share(tot[m] >= 23), int(m.sum()))
    add("total_count_pct", "all play frames", "total>=23 %", share(tot >= 23), len(tot))
    add("total_count_pct", "all play frames", "total p5", q3(tot)[5], len(tot))
    add("total_count_pct", "all play frames", "total p50", q3(tot)[50], len(tot))
    add("total_count_pct", "all play frames", "total p95", q3(tot)[95], len(tot))
    add("total_count_pct", "all play frames", "total mean", float(tot.mean()), len(tot))

    # --- 2-4 indicators and attribution, per team-frame
    groups = {
        "home>11": (R["lab"] == 0) & (R["own"] > 11),
        "away>11": (R["lab"] == 1) & (R["own"] > 11),
        "all>11": R["own"] > 11,
        "<=11": R["own"] <= 11,
        "all team-frames": np.ones(len(R["own"]), bool),
    }
    indicators = dict(mislabel_other_lt11=R["mis"], ghost_any=R["ghost"], ghost_slow=R["slow"],
                      frozen=R["frozen"], offpitch_any=R["off"], offpitch_beyond1m=R["beyond"],
                      near_touchline2m=R["touch"], young_any=R["young"], young_birth=R["young_b"],
                      young_death=R["young_d"])
    for g, m in groups.items():
        n = int(m.sum())
        for name, arr in indicators.items():
            add("indicator_pct", g, name, share(arr[m], MIN_N), n)
        add("indicator_pct", g, "ghost_count>=excess", share(R["gcnt"][m] >= R["own"][m] - MAX_PLAYERS, MIN_N), n)
        add("indicator_pct", g, "any of ghost/offpitch/young", share((R["ghost"] | R["off"] | R["young"])[m]), n)
        for k, lab in enumerate(CAUSES):
            add("cause_first_match_pct", g, lab, share(R["cause"][m] == k, MIN_N), n)
    m_all = groups["all>11"]
    add("ghosts_per_frame", "all>11", "mean ghost slots", float(R["gcnt"][m_all].mean()) if m_all.sum() >= MIN_N
        else np.nan, int(m_all.sum()))
    log("part 1 done")


# ============================================================================ part 2
def sample_eval(xy_orig, team, per, L_s, n_target, rng):
    """Hide stretches of one slot (L_s seconds), impute with method A, return per-frame errors (m).

    xy_orig: (N, S, 2) float32 with NaN where absent; the values before hiding are the reference.
    Stretches: slot visible on [s-1, s+L], all inside one period, not overlapping another hidden
    stretch of the same slot in the same batch (checked on [s-1, s+L]). Batches of BATCH stretches.
    """
    N, S = xy_orig.shape[:2]
    L = int(round(L_s * FPS))
    vis = np.isfinite(xy_orig[..., 0])
    CV = np.zeros((N + 1, S), np.int32)
    CV[1:] = np.cumsum(vis, 0)
    in_play = np.isin(per, (1, 2))
    _, _, rid = run_edges(per)
    errs, n_st, n_cand, n_hid, n_fb = [], 0, 0, 0, 0
    while n_st < n_target:
        hid = np.zeros((N, S), bool)
        chosen = 0
        tries = 0
        k_batch = min(BATCH, n_target - n_st)
        while chosen < k_batch and tries < 5_000_000:
            tries += 1
            j = int(rng.integers(S))
            s = int(rng.integers(1, N - L - 1))
            a, b = s - 1, s + L
            if not (rid[a] == rid[b] and in_play[s] and in_play[b - 1]):
                continue
            if CV[b + 1, j] - CV[a, j] != b + 1 - a:
                continue
            if hid[a:b + 1, j].any():
                continue
            hid[s:b, j] = True
            chosen += 1
        if chosen == 0:
            raise RuntimeError("no admissible stretch found")
        xy_d = xy_orig.copy()
        xy_d[hid] = np.nan
        ctx = k2.build_context(xy_d, team, per)
        t_c, j_c = ctx["t"], ctx["j"]
        hsel = hid[t_c, j_c]
        q = k2.quantities(ctx, t_c[hsel], j_c[hsel])
        truth = xy_orig[t_c[hsel], j_c[hsel]].astype(np.float64)
        pred = q["A"]
        # frames with no visible slot of any team after hiding: no team centroid, so the template term
        # is NaN; fall back to the dead-reckoning term D (the rule ki2 uses when no template exists)
        no_tmpl = ~np.isfinite(pred).all(1)
        n_fb += int(no_tmpl.sum())
        pred = np.where(no_tmpl[:, None], q["D"], pred)
        errs.append(np.hypot(*(pred - truth).T))
        n_hid += int(hid.sum())
        n_cand += int(hsel.sum())
        n_st += chosen
        del ctx, xy_d, hid, q
    e = np.concatenate(errs)
    return e, n_st, n_cand / max(n_hid, 1), n_fb / max(len(e), 1)


def part2(bar_xy, bar_team, bar_per, rows):
    rng = np.random.default_rng(0)
    for L_s in LENS_S:
        e, n_st, cov, fb = sample_eval(bar_xy, bar_team, bar_per, L_s, N_BIN, rng)
        log(f"BAR-ATH {L_s} s: {n_st} stretches, {len(e)} hidden frames evaluated, candidate coverage {cov:.3f}, "
            f"D fallback {100 * fb:.4f} %")
        _add_err(rows, "BAR-ATH", L_s, e, n_st, cov, fb)

    pooled = {L_s: [[], 0, [], []] for L_s in LENS_S}
    for i, gid in enumerate(dfl_lib.MATCHES):
        truth = k2.load_truth(gid)
        xy_d = k2.degrade(truth, 1000 + i)
        rng_i = np.random.default_rng(i)
        for L_s in LENS_S:
            e, n_st, cov, fb = sample_eval(xy_d, truth["team"], truth["period"], L_s, N_DFL_PER_MATCH, rng_i)
            pooled[L_s][0].append(e)
            pooled[L_s][1] += n_st
            pooled[L_s][2].append(cov)
            pooled[L_s][3].append(fb)
        log(f"DFL match {i + 1}/{len(dfl_lib.MATCHES)} done")
        del truth, xy_d
    for L_s in LENS_S:
        e = np.concatenate(pooled[L_s][0])
        cov = float(np.mean(pooled[L_s][2]))
        fb = float(np.mean(pooled[L_s][3]))
        _add_err(rows, "DFL degraded", L_s, e, pooled[L_s][1], cov, fb)


def _add_err(rows, group, L_s, e, n_st, cov, fb):
    key = f"{L_s}s"
    rows.append(dict(part="2", metric="n_frames", group=group, key=key, value=float(len(e)), n=n_st))
    rows.append(dict(part="2", metric="median_m", group=group, key=key,
                     value=float(np.median(e)) if len(e) >= MIN_N else np.nan, n=len(e)))
    rows.append(dict(part="2", metric="p90_m", group=group, key=key,
                     value=float(np.percentile(e, 90)) if len(e) >= MIN_N else np.nan, n=len(e)))
    rows.append(dict(part="2", metric="candidate_coverage", group=group, key=key, value=cov, n=len(e)))
    rows.append(dict(part="2", metric="fallback_to_D_pct", group=group, key=key, value=100 * fb, n=len(e)))


# ============================================================================ main
def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    os.makedirs(OUT, exist_ok=True)
    tr, tr_c, pid, periods = load_barath()
    log(f"BAR-ATH loaded (submission path, clean_goalkeepers): {tr_c.n_frames} frames, {tr_c.n_slots} slots")
    team = np.asarray(tr_c.equipo).astype(np.int8)
    xy = tr_c.metros(tr_c.xy).astype(np.float64)
    del tr
    rows = []
    part1(xy, team, pid, rows)
    del xy
    bar_xy = tr_c.metros(tr_c.xy).astype(np.float32)
    bar_per = np.where(pid >= 0, pid + 1, 0).astype(np.int8)
    del tr_c
    part2(bar_xy, team, bar_per, rows)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "summary.csv"), index=False)

    p1 = df[df.part == "1"]
    for metric in p1.metric.unique():
        part = p1[p1.metric == metric]
        piv = part.pivot_table(index="key", columns="group", values="value", aggfunc="first", sort=False)
        ns = part.groupby("group", sort=False)["n"].first()
        print(f"\n== part 1: {metric} ==")
        print(piv.round(2).to_string())
        print("n:", ", ".join(f"{g}={int(ns[g]) if pd.notna(ns[g]) else 'nan'}" for g in ns.index))

    p2 = df[(df.part == "2") & df.metric.isin(["median_m", "p90_m", "n_frames", "candidate_coverage"])]
    print("\n== part 2: imputation error, method A (m) ==")
    for metric in ("n_frames", "median_m", "p90_m", "candidate_coverage"):
        part = p2[p2.metric == metric]
        piv = part.pivot_table(index="key", columns="group", values="value", aggfunc="first", sort=False)
        print(f"\n{metric}:")
        print(piv.round(3).to_string())
    log(f"wrote {os.path.join(OUT, 'summary.csv')}")


if __name__ == "__main__":
    main()
