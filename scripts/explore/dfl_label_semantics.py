"""Semantics and timing of the DFL provider labels (BallPossession, BallStatus) against the human
events and the geometry, to check whether DFL labels possession the way our GT defines it
(docs/notes/competition/possession-definition.md): last team keeps loose balls, a change needs
control, a dead ball always cuts a spell.

Measures (pooled over the 7 matches, per-match spread reported):
  1. event team vs label at the event frame and at +-5 / +-25 frames.
  2. possession changes H<->A while alive: lag to the nearest action of the NEW and OLD team,
     ball speed / height, distance ball -> nearest player of each team, frame of "control"
     (first moment the team's nearest player is within 2 m of the ball, closest to the change).
  3. unsuccessful passes: where the label changes relative to the pass and to the next event
     of the other team.
  4. TacklingGame (PossessionChange true/false, ground/air): label change within +-1 s.
  5. ShotAtGoal by subtype: label 1 s and 2 s later (shooter / other team / dead).
  6. Dead-ball episodes (status 0): restart event at start and end, lags, duration per restart
     type, ball position at the start (outside the pitch?), unmatched restarts and episodes.
  7. Two concrete examples (one possession change, one throw-in dead ball) printed as tables.

    uv run python scripts/explore/dfl_label_semantics.py

Only aggregates are printed for the examples' context; the examples are DFL rows (public data
from other matches). Intermediate tables go to out/explore/dfl_eda/.
"""
import gc
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dfl_lib import FPS, MATCHES, ROOT, load_game, spells  # noqa: E402

OUT = os.path.join(ROOT, "out", "explore", "dfl_eda")
SEC = FPS  # frames per second
OFFSETS = [-25, -5, 0, 5, 25]
ACTION_TYPES = ["Play", "ShotAtGoal", "BallClaiming", "OtherBallAction", "TacklingGame", "BallDeflection"]
TEAM_TYPES = ["Play", "ShotAtGoal", "BallClaiming", "OtherBallAction", "ThrowIn", "FreeKick",
              "CornerKick", "GoalKick", "KickOff", "TacklingGame"]
RESTART_TYPES = ["ThrowIn", "CornerKick", "GoalKick", "FreeKick", "KickOff", "Penalty", "Foul",
                 "Offside", "Substitution", "FinalWhistle", "GoalDisallowed", "PenaltyNotAwarded",
                 "ShotWide"]
CONTROL_M = 2.0       # metres: "in control" proxy (nearest player of a team to the ball)
WIN = np.arange(-25, 26)  # +-1 s window for control searches


def _attr(d, suffix):
    for k, v in d.items():
        if k.endswith(suffix):
            return v
    return None


def prep_events(g):
    """Drop Delete rows and events far from the tracked timeline; add parsed attributes."""
    ev = g.events[(g.events.type != "Delete") & (g.events.gap_ms < 1000)].reset_index(drop=True).copy()
    N = len(g.period)
    dicts = [json.loads(a) for a in ev["attrs"]]
    ev["evaluation"] = [d.get("Play.Evaluation") for d in dicts]
    ev["poss_change"] = [d.get("TacklingGame.PossessionChange") for d in dicts]
    ev["tackle_type"] = [d.get("TacklingGame.Type") for d in dicts]
    ms = np.array([int(datetime.fromisoformat(_attr(d, "DecisionTimestamp")).timestamp() * 1000)
                   if _attr(d, "DecisionTimestamp") else -1 for d in dicts], dtype=np.int64)
    rf = np.clip(np.searchsorted(g.t_ms, ms), 0, N - 1)
    # EventTime is the restart moment (matches dead-ball end); DecisionTimestamp is kept only as a
    # diagnostic (it sits ~12 s before EventTime for throw-ins, see section 6)
    ev["dec_frame"] = np.where(ms >= 0, rf, -1)
    ev["rframe"] = ev["frame"].values
    ev["sub0"] = ev["subtype"].str.split("/").str[0]
    return ev


def nearest_lag(frames, teams, i, team, win=50):
    """Signed frame offset (event - i) of the nearest event of `team` within +-win; NaN if none."""
    d = frames[teams == team] - i
    sel = d[np.abs(d) <= win]
    if sel.size == 0:
        return np.nan
    return float(sel[np.argmin(np.abs(sel))])


def closest_control(dx, i, thr=CONTROL_M):
    """Offset in +-1 s around i of the frame where dx <= thr, closest to 0; NaN if none."""
    v = dx[np.clip(i + WIN, 0, len(dx) - 1)]
    ok = np.flatnonzero(v <= thr)
    if ok.size == 0:
        return np.nan
    return float(WIN[ok][np.argmin(np.abs(WIN[ok]))])


def control_run(dx, i, thr=CONTROL_M, cap=75):
    """Frames, ending at i, during which the NEW team's nearest player stayed within thr m."""
    n = 0
    while n < cap and i - n >= 0 and dx[i - n] <= thr:
        n += 1
    return float(n)


def control_gap(dx, i, thr=CONTROL_M, cap=75):
    """Frames between the change and the last moment (before i) the OLD team was within thr m."""
    for k in range(1, cap + 1):
        j = i - k
        if j < 0:
            return np.nan
        if dx[j] <= thr:
            return float(k)
    return float(cap)


def argmin_offset(dx, i):
    v = dx[np.clip(i + WIN, 0, len(dx) - 1)]
    v = np.where(np.isnan(v), np.inf, v)
    return float(WIN[np.argmin(v)]) if np.isfinite(v).any() else np.nan


def analyse(gid):
    g = load_game(gid)
    N = len(g.period)
    L, W = g.info["pitch"]
    lab = np.where(g.status != 1, 2, g.poss - 1).astype(np.int8)  # 0 H, 1 A, 2 D, -1 missing
    ev = prep_events(g)
    res = {"gid": gid, "minutes": N / SEC / 60, "dead_pct": 100 * np.mean(g.status == 0)}
    lab_chr = np.where(g.status != 1, "D", np.where(g.poss == 1, "H", "A"))
    res["spells_per_min"] = len(spells(lab_chr)) / res["minutes"]  # alive runs and dead runs, H/A/D
    type_counts = []  # rows: type, offset, n_total, n_alive, n_equal, n_dead

    # 1. event team vs label ------------------------------------------------------------------
    tev = ev[ev.type.isin(TEAM_TYPES) & (ev.team >= 0)]
    for typ, sub in list(tev.groupby("type")) + [("ALL", tev)]:
        for o in OFFSETS:
            l = lab[np.clip(sub.frame.values + o, 0, N - 1)]
            eq = l == sub.team.values
            alive = (l == 0) | (l == 1)
            type_counts.append(dict(type=typ, offset=o, n_total=len(l), n_alive=int(alive.sum()),
                                    n_equal=int((eq & alive).sum()), n_dead=int((l == 2).sum())))

    # 2. possession changes while alive --------------------------------------------------------
    same = g.period[1:] == g.period[:-1]
    prev, cur = lab[:-1], lab[1:]
    ch = np.flatnonzero(same & (prev >= 0) & (prev < 2) & (cur >= 0) & (cur < 2) & (prev != cur)) + 1
    dist = np.linalg.norm(g.xy - g.ball[:, None, :], axis=2)
    dist = np.where(np.isnan(dist), np.inf, dist)
    dteam = []
    for t in (0, 1):
        m = np.where((g.team == t)[None, :], dist, np.inf).min(axis=1)
        dteam.append(np.where(np.isfinite(m), m, np.nan))
    act = ev[ev.type.isin(ACTION_TYPES) & (ev.team >= 0)]
    af, at = act.frame.values, act.team.values
    rows = []
    for i in ch:
        new_for_run, old_for_run = int(lab[i]), 1 - int(lab[i])
        new = int(lab[i])
        old = 1 - new
        rows.append(dict(
            gid=gid, frame=int(i), period=int(g.period[i]), new_team=new,
            lag_new_s=nearest_lag(af, at, i, new) / SEC, lag_old_s=nearest_lag(af, at, i, old) / SEC,
            speed=float(g.ball_speed[i]), z=float(g.ball_z[i]),
            speed_m10=float(g.ball_speed[max(i - 10, 0)]), speed_p10=float(g.ball_speed[min(i + 10, N - 1)]),
            d_new=float(dteam[new][i]), d_old=float(dteam[old][i]),
            ctrl_new_off=closest_control(dteam[new], i), ctrl_old_off=closest_control(dteam[old], i),
            argmin_new_off=argmin_offset(dteam[new], i), argmin_old_off=argmin_offset(dteam[old], i),
            new_run_frames=control_run(dteam[new_for_run], i),
            old_gap_frames=control_gap(dteam[old_for_run], i),
            ball_x=float(g.ball[i, 0]), ball_y=float(g.ball[i, 1])))
    changes = pd.DataFrame(rows)
    res["changes"] = len(changes)
    res["changes_per_min"] = len(changes) / res["minutes"]

    # 3. unsuccessful passes -------------------------------------------------------------------
    passes = ev[(ev.type == "Play") & (ev.team >= 0) & ev.sub0.isin(["Pass", "Cross"])].copy()
    passes["unsucc"] = passes.evaluation.eq("unsuccessful")
    up = []
    for _, p in passes.iterrows():
        f, T = int(p.frame), int(p.team)
        O = 1 - T
        # first change to the other team in [f-1 s, f+8 s]
        lo, hi = np.searchsorted(ch, f - SEC), np.searchsorted(ch, f + 8 * SEC, side="right")
        cands = [c for c in ch[lo:hi] if lab[c] == O]
        c_lag = (cands[0] - f) / SEC if cands else np.nan
        nxt = act[(act.team == O) & (act.frame > f)]
        n_frame = int(nxt.frame.iloc[0]) if len(nxt) else -1
        lp = lab[f]
        rel = "missing" if lp < 0 else "dead" if lp == 2 else "passer" if lp == T else "other"
        up.append(dict(gid=gid, unsucc=bool(p.unsucc), label_at_pass=rel,
                       change_to_other_lag_s=c_lag,
                       next_other_event_lag_s=(n_frame - f) / SEC if n_frame >= 0 else np.nan,
                       change_minus_next_other_event_s=(cands[0] - n_frame) / SEC
                       if cands and n_frame >= 0 else np.nan))
    up = pd.DataFrame(up)

    # 4. tackles -------------------------------------------------------------------------------
    tk = ev[ev.type == "TacklingGame"].copy()
    tr = []
    for _, t in tk.iterrows():
        f, W_team = int(t.frame), int(t.team)
        lb, la = lab[max(f - SEC, 0)], lab[min(f + SEC, N - 1)]
        changed = bool((lb in (0, 1)) and (la in (0, 1)) and lb != la)
        tr.append(dict(gid=gid, poss_change=t.poss_change, tackle_type=t.tackle_type, changed=changed,
                       after_is_winner=bool(la == W_team) if la in (0, 1) else np.nan,
                       after_dead=bool(la == 2), before_is_winner=bool(lb == W_team) if lb in (0, 1) else np.nan,
                       before_dead=bool(lb == 2)))
    tk = pd.DataFrame(tr)

    # 5. shots ---------------------------------------------------------------------------------
    sh = ev[ev.type == "ShotAtGoal"]
    sr = []
    for _, s in sh.iterrows():
        f, S_team = int(s.frame), int(s.team)
        row = dict(gid=gid, subtype=s.sub0)
        for k in (25, 50):
            l = lab[min(f + k, N - 1)]
            row[f"after{k}_shooter"] = bool(l == S_team)
            row[f"after{k}_other"] = bool(l == 1 - S_team)
            row[f"after{k}_dead"] = bool(l == 2)
        sr.append(row)
    sh = pd.DataFrame(sr)

    # 6. dead-ball episodes and restarts -------------------------------------------------------
    dead = (g.status == 0).astype(np.int8)
    edges = np.diff(np.r_[0, dead, 0])
    s0, e0 = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    eps = []
    for s, e in zip(s0, e0):
        cut = [p for p in range(s + 1, e) if g.period[p] != g.period[p - 1]]
        bounds = [s] + cut + [e]
        for a, b in zip(bounds[:-1], bounds[1:]):
            eps.append((a, b, int(g.period[a])))
    rs = ev[ev.type.isin(RESTART_TYPES) | ((ev.type == "ShotAtGoal") & (ev.sub0 == "SuccessfulShot"))].copy()
    rs["rtype"] = np.where((rs.type == "ShotAtGoal"), "Goal", rs.type)
    rf, rt, rdec = rs.rframe.values, rs.rtype.values, rs.dec_frame.values
    ev_f = ev.frame.values
    ev_lab = np.where(ev.type.values == "Play", "Play/" + ev.sub0.fillna("").values,
                      np.where(ev.type.values == "ShotAtGoal", "Shot/" + ev.sub0.fillna("").values,
                               ev.type.values))
    ep_rows = []
    for a, b, per in eps:
        pm = np.flatnonzero((ev_f <= a) & (ev_f >= a - 10 * SEC))
        prev_type = ev_lab[pm[-1]] if pm.size else "none"
        prev_lag = (a - ev_f[pm[-1]]) / SEC if pm.size else np.nan
        if b - a < 1:
            continue
        m_s = np.flatnonzero(np.abs(rf - a) <= 3 * SEC)
        i_s = m_s[np.argmin(np.abs(rf[m_s] - a))] if m_s.size else None
        m_e = np.flatnonzero(np.abs(rf - b) <= 5 * SEC)
        i_e = m_e[np.argmin(np.abs(rf[m_e] - b))] if m_e.size else None
        x, y = float(g.ball[a, 0]), float(g.ball[a, 1])
        out_d = max(-x, x - L, -y, y - W)  # > 0: ball outside the pitch rectangle
        # if the ball is out at the start: seconds since it was last inside the pitch (within 10 s)
        lag_out = np.nan
        if out_d > 0:
            w0 = max(a - 10 * SEC, 0)
            bx, by = g.ball[w0:a + 1, 0], g.ball[w0:a + 1, 1]
            inside = np.flatnonzero((bx >= 0) & (bx <= L) & (by >= 0) & (by <= W))
            if inside.size:
                lag_out = (a - (w0 + inside[-1])) / SEC
        ep_rows.append(dict(
            gid=gid, period=per, start=int(a), end=int(b), dur_s=(b - a) / SEC,
            start_type=rt[i_s] if i_s is not None else "none",
            start_lag_s=(a - rf[i_s]) / SEC if i_s is not None else np.nan,
            end_type=rt[i_e] if i_e is not None else "none",
            end_lag_s=(rf[i_e] - b) / SEC if i_e is not None else np.nan,
            prev_type=prev_type, prev_lag_s=prev_lag, out_lag_s=lag_out,
            ball_out_m=out_d, ball_z=float(g.ball_z[a]), ball_speed=float(g.ball_speed[a]),
            edge_start=bool(a == 0 or g.period[a] != g.period[a - 1]),
            edge_end=bool(b == N)))
    eps_df = pd.DataFrame(ep_rows)
    # reverse direction: every restart event should have a dead-ball episode nearby
    rv = []
    for k in range(len(rs)):
        near = [(a, b) for a, b, _ in eps if (a <= rf[k] + 3 * SEC and b >= rf[k] - 3 * SEC)]
        ends = np.array([b for _, b, _ in eps]) if eps else np.array([0])
        starts_ = np.array([a for a, _, _ in eps]) if eps else np.array([0])
        ev_end = (rf[k] - ends[np.argmin(np.abs(ends - rf[k]))]) / SEC
        ev_start = (rf[k] - starts_[np.argmin(np.abs(starts_ - rf[k]))]) / SEC
        dec_end = ((rdec[k] - ends[np.argmin(np.abs(ends - rdec[k]))]) / SEC) if rdec[k] >= 0 else np.nan
        rv.append(dict(gid=gid, rtype=rt[k], has_dead=len(near) > 0, frame=int(rf[k]),
                       event_minus_nearest_end_s=ev_end, event_minus_nearest_start_s=ev_start,
                       decision_minus_nearest_end_s=dec_end))
    rv = pd.DataFrame(rv)
    res["episodes"] = len(eps_df)
    res["episodes_per_min"] = len(eps_df) / res["minutes"]

    del g
    gc.collect()
    return res, pd.DataFrame(type_counts), changes, up, tk, sh, eps_df, rv, ev


def spread(vals):
    v = np.asarray(vals, float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return "n/a"
    return f"{np.median(v):.2f} [{v.min():.2f}-{v.max():.2f}]"


def pct(x, q=(10, 25, 50, 75, 90)):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return "n/a"
    return " ".join(f"p{k}={np.percentile(x, k):.2f}" for k in q) + f" (n={x.size})"


def hist(x, edges):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    counts, _ = np.histogram(x, bins=edges)
    return " | ".join(f"[{a:g},{b:g})={c}" for a, b, c in zip(edges[:-1], edges[1:], counts))


def main():
    os.makedirs(OUT, exist_ok=True)
    results, tcs, chs, ups, tks, shs, epss, rvs = [], [], [], [], [], [], [], []
    examples = None
    for gid in MATCHES:
        res, tc, ch, up, tk, sh, ep, rv, ev = analyse(gid)
        results.append(res)
        tcs.append(tc.assign(gid=gid)); chs.append(ch); ups.append(up); tks.append(tk)
        shs.append(sh); epss.append(ep); rvs.append(rv)
        print(f"done {gid} changes={res['changes']} episodes={res['episodes']} "
              f"restarts={len(rv)}", flush=True)

    R = pd.DataFrame(results)
    TC = pd.concat(tcs)
    CH = pd.concat(chs, ignore_index=True)
    UP = pd.concat(ups, ignore_index=True)
    TK = pd.concat(tks, ignore_index=True)
    SH = pd.concat(shs, ignore_index=True)
    EP = pd.concat(epss, ignore_index=True)
    RV = pd.concat(rvs, ignore_index=True)
    for name, df in dict(matches=R, type_counts=TC, changes=CH, unsucc_passes=UP, tackles=TK,
                         shots=SH, episodes=EP, restarts=RV).items():
        df.to_csv(os.path.join(OUT, f"label_semantics_{name}.csv"), index=False)

    print("\n== 0. matches: minutes, dead %, changes/min, episodes/min (median [min-max])")
    print(f"  minutes {spread(R.minutes)} | dead% {spread(R.dead_pct)} | "
          f"changes/min {spread(R.changes_per_min)} | episodes/min {spread(R.episodes_per_min)}")

    print("\n== 1. event team == label (alive only), by offset in frames (pooled)")
    tc = TC.groupby(["type", "offset"])[["n_total", "n_alive", "n_equal", "n_dead"]].sum()
    tc["eq_alive_pct"] = 100 * tc.n_equal / tc.n_alive
    tc["dead_pct"] = 100 * tc.n_dead / tc.n_total
    print(tc.round(1).to_string())
    print("  per-match spread, ALL types, equal-among-alive % at each offset:")
    for o in OFFSETS:
        v = TC[(TC.type == "ALL") & (TC.offset == o)]
        vals = 100 * v.n_equal / v.n_alive
        print(f"    offset {o:+d}: {spread(vals)}")

    print("\n== 2. possession changes while alive (pooled)")
    print(f"  changes: {len(CH)}; new team home {int((CH.new_team == 0).sum())}, away {int((CH.new_team == 1).sum())}")
    print("  lag to nearest action of NEW team (s), signed (event - change):")
    print("   ", pct(CH.lag_new_s / 1, (10, 25, 50, 75, 90)))
    print("   ", hist(CH.lag_new_s, np.array([-99, -2, -1, -0.5, 0, 0.5, 1, 2, 99])))
    print("  lag to nearest action of OLD team (s):")
    print("   ", pct(CH.lag_old_s))
    print("    within +-0.5 s of change: new team %.1f%%, old team %.1f%%" % (
        100 * np.mean(np.abs(CH.lag_new_s) <= 0.5), 100 * np.mean(np.abs(CH.lag_old_s) <= 0.5)))
    print("  ball speed at change (m/s):", pct(CH.speed))
    print("  share of changes with ball speed > 5 m/s: %.1f%%, > 10 m/s: %.1f%%" % (
        100 * np.mean(CH.speed > 5), 100 * np.mean(CH.speed > 10)))
    print("  ball z at change (m):", pct(CH.z))
    print("  distance ball -> nearest NEW-team player at change (m):", pct(CH.d_new))
    print("  distance ball -> nearest OLD-team player at change (m):", pct(CH.d_old))
    print("  share with new-team player <= 2 m at change: %.1f%%; old-team <= 2 m: %.1f%%" % (
        100 * np.mean(CH.d_new <= 2), 100 * np.mean(CH.d_old <= 2)))
    print("  control run of NEW team before change (frames with NEW nearest <= 2 m, ending at change, cap 75):",
          pct(CH.new_run_frames, (10, 25, 50, 75, 90)))
    print("  gap since OLD team last within 2 m (frames before change, cap 75):", pct(CH.old_gap_frames, (10, 25, 50, 75, 90)))
    print("  share of changes where NEW team already held <= 2 m for >= 5 frames before: %.1f%%" % (
        100 * np.mean(CH.new_run_frames >= 5)))
    print("  argmin offset of distance to ball, +-1 s (NEW team):", pct(CH.argmin_new_off, (10, 25, 50, 75, 90)))
    print("  argmin offset (OLD team):", pct(CH.argmin_old_off, (10, 25, 50, 75, 90)))
    print("  per-match median lag NEW team (s):", spread(CH.groupby("gid").lag_new_s.median().values))
    print("  per-match median ball speed at change:", spread(CH.groupby("gid").speed.median().values))
    print("  spells per minute (alive H/A runs + dead runs):", spread(R.spells_per_min))
    print("  ball speed 10 frames before change (m/s):", pct(CH.speed_m10, (10, 25, 50, 75, 90)))
    print("  ball speed 10 frames after change (m/s):", pct(CH.speed_p10, (10, 25, 50, 75, 90)))

    print("\n== 3. unsuccessful passes vs changes (pooled)")
    for name, sub in [("unsuccessful", UP[UP.unsucc]), ("successful", UP[~UP.unsucc])]:
        ok = sub.change_to_other_lag_s.notna()
        print(f"  {name}: n={len(sub)}; change to other team in [-1 s,+8 s]: {100 * ok.mean():.1f}%")
        print("    change lag from pass (s):", pct(sub.change_to_other_lag_s))
        print("    next other-team action lag from pass (s):", pct(sub.next_other_event_lag_s))
        print("    change minus next other-team action (s):", pct(sub.change_minus_next_other_event_s))
        rel = sub.label_at_pass.value_counts(normalize=True).mul(100).round(1).to_dict()
        print("    label at pass:", rel)

    print("\n== 4. TacklingGame (+-1 s around the tackle, pooled)")
    tt = TK.copy()
    tt["after_is_winner"] = tt.after_is_winner.astype(float)
    grp = tt.groupby(["poss_change", "tackle_type"]).agg(
        n=("changed", "size"), changed_pct=("changed", lambda s: 100 * s.mean()),
        after_winner_pct=("after_is_winner", lambda s: 100 * s.mean()),
        before_winner_pct=("before_is_winner", lambda s: 100 * s.astype(float).mean()),
        before_dead_pct=("before_dead", lambda s: 100 * s.mean()),
        after_dead_pct=("after_dead", lambda s: 100 * s.mean()))
    print(grp.round(1).to_string())
    print("  per-match changed %% (PossessionChange=true): %s" % spread(
        100 * tt[tt.poss_change == "true"].groupby("gid").changed.mean().values))
    print("  per-match changed %% (PossessionChange=false): %s" % spread(
        100 * tt[tt.poss_change == "false"].groupby("gid").changed.mean().values))

    print("\n== 5. ShotAtGoal by subtype (label after 1 s / 2 s; pooled)")
    sg = SH.groupby("subtype").agg(
        n=("gid", "size"),
        s1_shooter=("after25_shooter", lambda s: 100 * s.mean()),
        s1_other=("after25_other", lambda s: 100 * s.mean()),
        s1_dead=("after25_dead", lambda s: 100 * s.mean()),
        s2_shooter=("after50_shooter", lambda s: 100 * s.mean()),
        s2_other=("after50_other", lambda s: 100 * s.mean()),
        s2_dead=("after50_dead", lambda s: 100 * s.mean()))
    print(sg.round(1).to_string())

    print("\n== 6. dead-ball episodes (status 0) and restarts (pooled)")
    print(f"  episodes: {len(EP)} (edge at period start/end: {int((EP.edge_start | EP.edge_end).sum())})")
    print("  duration (s) of all episodes:", pct(EP.dur_s))
    print("  start type (restart event within +-3 s of episode start):")
    print(EP.start_type.value_counts().to_string())
    print("  start lag: episode start minus event (s):", pct(EP.start_lag_s, (10, 25, 50, 75, 90)))
    print("  end type (restart event within +-5 s of episode end):")
    print(EP.end_type.value_counts().to_string())
    print("  end lag: restart event minus episode end (s):", pct(EP.end_lag_s, (10, 25, 50, 75, 90)))
    dur = EP.groupby("end_type").dur_s.agg(["size", "median", lambda s: s.quantile(.25),
                                            lambda s: s.quantile(.75)])
    dur.columns = ["n", "median_s", "p25_s", "p75_s"]
    print("  duration by end type:")
    print(dur.round(2).to_string())
    print("  per-match median duration of ThrowIn episodes (s):", spread(
        EP[EP.end_type == "ThrowIn"].groupby("gid").dur_s.median().values))
    print("  per-match median duration of CornerKick episodes (s):", spread(
        EP[EP.end_type == "CornerKick"].groupby("gid").dur_s.median().values))
    print("  per-match median duration of KickOff episodes (s):", spread(
        EP[EP.end_type == "KickOff"].groupby("gid").dur_s.median().values))
    print("  ball outside pitch rectangle at episode start (share, by end type):")
    o = EP.assign(out=EP.ball_out_m > 0).groupby("end_type").agg(
        n=("out", "size"), out_pct=("out", lambda s: 100 * s.mean()),
        out_m_median=("ball_out_m", "median"))
    print(o.round(2).to_string())
    print("  event just before the dead ball (within 10 s), share and median lag (s):")
    pv = EP.groupby("prev_type").agg(n=("dur_s", "size"), share=("dur_s", lambda s: 100 * len(s) / len(EP)),
                                     lag_p50=("prev_lag_s", "median"), dur_p50=("dur_s", "median"))
    print(pv.sort_values("n", ascending=False).head(12).round(2).to_string())
    print("  ball outside pitch at episode start, by START type (share, n, median outside distance m):")
    o2 = EP.assign(out=EP.ball_out_m > 0).groupby("start_type").agg(
        n=("out", "size"), out_pct=("out", lambda s: 100 * s.mean()), out_m_median=("ball_out_m", "median"))
    print(o2.round(2).to_string())
    print("  restart timing vs nearest dead-ball boundary (s), by restart type (pooled over matches):")
    rt = RV.groupby("rtype").agg(
        n=("rtype", "size"),
        ev_minus_end_p50=("event_minus_nearest_end_s", "median"),
        ev_minus_end_iqr=("event_minus_nearest_end_s", lambda s: s.quantile(.75) - s.quantile(.25)),
        ev_minus_start_p50=("event_minus_nearest_start_s", "median"),
        decision_minus_end_p50=("decision_minus_nearest_end_s", "median"))
    print(rt.round(2).to_string())
    oo = EP[EP.ball_out_m > 0]
    print("  ball out at start: seconds since the ball was last inside the pitch (n=%d):" % len(oo), pct(oo.out_lag_s))
    print("  ball z at episode start (m), by end type (median):",
          EP.groupby("end_type").ball_z.median().round(2).to_dict())
    print("  ball speed at episode start (m/s), median:", round(float(EP.ball_speed.median()), 2))
    print("  unmatched (no restart event): episodes with start_type none: %d (%.1f%%), end_type none: %d (%.1f%%)" % (
        int((EP.start_type == "none").sum()), 100 * (EP.start_type == "none").mean(),
        int((EP.end_type == "none").sum()), 100 * (EP.end_type == "none").mean()))
    print("  reverse: restart events with a dead-ball episode within +-3 s:")
    rv = RV.groupby("rtype").agg(n=("has_dead", "size"), with_dead_pct=("has_dead", lambda s: 100 * s.mean()))
    print(rv.round(1).to_string())
    print("  per-match share of restarts without dead ball: %s" % spread(
        100 * (1 - RV.groupby("gid").has_dead.mean()).values))
    print("  per-match share of episodes without restart at either end: %s" % spread(
        100 * ((EP.start_type == "none") & (EP.end_type == "none")).groupby(EP.gid).mean().values))

    # 7. examples ------------------------------------------------------------------------------
    print_examples(CH, EP)


def print_examples(CH, EP):
    gid = MATCHES[0]
    g = load_game(gid)
    N = len(g.period)
    L, W = g.info["pitch"]
    lab = np.where(g.status != 1, "D", np.where(g.poss == 1, "H", "A"))
    ev = prep_events(g)
    dist = np.linalg.norm(g.xy - g.ball[:, None, :], axis=2)
    dist = np.where(np.isnan(dist), np.inf, dist)
    dteam = []
    for t in (0, 1):
        m = np.where((g.team == t)[None, :], dist, np.inf).min(axis=1)
        dteam.append(np.where(np.isfinite(m), m, np.nan))

    def show(i, lo, hi, title):
        print(f"\n-- {title} (match {gid}, anchor frame {i})")
        print(f"  {'off_s':>6} {'poss':>5} {'status':>6} {'ball_x':>7} {'ball_y':>7} {'z':>5} {'v_m/s':>6} "
              f"{'dH':>6} {'dA':>6}  events (type/team within the frame)")
        for k in range(lo, hi + 1):
            j = i + k
            if j < 0 or j >= N:
                continue
            e = ev[(ev.frame == j)]
            etxt = ",".join(f"{r.type}/{'H' if r.team == 0 else 'A'}" for r in e.itertuples()) or "-"
            print(f"  {k / SEC:6.2f} {lab[j]:>5} {int(g.status[j]):>6} {g.ball[j, 0]:7.2f} {g.ball[j, 1]:7.2f} "
                  f"{g.ball_z[j]:5.2f} {g.ball_speed[j]:6.2f} {dteam[0][j]:6.2f} {dteam[1][j]:6.2f}  {etxt}")

    # typical change: lag to the new team's nearest action closest to the median, same match
    c = CH[CH.gid == gid].dropna(subset=["lag_new_s"])
    med = c.lag_new_s.median()
    row = c.iloc[np.argmin(np.abs(c.lag_new_s.values - med))]
    i = int(row.frame)
    print(f"\nExample change: new team {'H' if row.new_team == 0 else 'A'}; median lag of the NEW team's "
          f"nearest action was {med:.2f} s (pooled median, this match example lag {row.lag_new_s:.2f} s).")
    show(i, -12, 12, "possession change (frame offsets 1/25 s)")

    # typical throw-in dead ball: duration closest to the median throw-in duration in this match
    ti = EP[(EP.gid == gid) & (EP.end_type == "ThrowIn")]
    if len(ti):
        med_d = ti.dur_s.median()
        r = ti.iloc[np.argmin(np.abs(ti.dur_s.values - med_d))]
        a, b = int(r.start), int(r.end)
        print(f"\nExample throw-in dead ball: start lag to ThrowIn {r.start_lag_s:.2f} s, duration {r.dur_s:.1f} s, "
              f"end lag to ThrowIn event {r.end_lag_s:.2f} s, ball outside pitch by {r.ball_out_m:.2f} m at start.")
        show(a, -25, 3, "dead ball start (ball leaves the pitch)")
        show(b, -3, 3, "dead ball end (restart)")


if __name__ == "__main__":
    main()
