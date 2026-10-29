"""EDA of the DFL/IDSSE player tracking (7 matches) compared with BAR-ATH and Metrica.

Measures, per DFL match (one at a time, then min-max over the 7):
  - match overview (title, competition, result, pitch, half durations, subs, cards, goals);
  - timeline integrity (raw ball frame numbers N and timestamps T, loader frame_n);
  - players on the pitch per frame, per team, first/last frame of each half (kick-off?);
  - missingness: runs and gaps per slot and half;
  - positions outside the pitch, goalkeeper geometry (box / central third) and team orientation;
  - speeds: provider speed (g.speed) against finite differences of the positions, alive vs dead;
  - jitter (acceleration) and implausible speeds (> 12 m/s);
  - referees, coincident slots, empty-frame runs, other anomalies.
The same measures run on BAR-ATH (atd.load, metres = normalised * CAMPO, graded halves only)
and on Metrica (gid 1..3, metrica_lib). Only aggregates of BAR-ATH are printed.

    uv run python scripts/explore/dfl_tracking.py

Needs the DFL cache (built by scripts/explore/dfl_lib.py) and the raw position XML in
data/external/dfl/ (read line by line to get the ball timestamps; ~1 min per match).
Outputs: out/explore/dfl_eda/dfl_tracking_metrics.csv and dfl_tracking_overview.csv.
"""
import json
import os
import re
import sys
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402  (paths, sys.path for mtah_2027 and the official scorer)
from common import HALVES, ROOT  # noqa: E402
from mtah_2027 import atd  # noqa: E402
import metrica_lib  # noqa: E402
from dfl_lib import DDIR, FPS, MATCHES, load_game  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
OUT_DIR = os.path.join(ROOT, "out", "explore", "dfl_eda")
os.makedirs(OUT_DIR, exist_ok=True)

FAST = 12.0                    # m/s, implausible for a player
CENTRE = np.array([52.5, 34.0])
BOX_Y = (13.84, 54.16)         # penalty area, metres (105 x 68 pitch)
BOX_DEPTH = 16.5
MIN_FRAMES_GK = 250            # 10 s present, to be a goalkeeper candidate
BAR_CAMPO = atd.CAMPO.astype(np.float64)  # (105.3, 68.0)


# ----------------------------------------------------------------------------- helpers

def runs_of(mask):
    """[(start, stop)] of each True run of a 1-D boolean array (stop exclusive)."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def segments(period):
    """Contiguous runs of each period value > 0 (Metrica has 0 outside play)."""
    out = []
    for p in np.unique(period):
        if p > 0:
            out += runs_of(period == p)
    return sorted((int(a), int(b)) for a, b in out)


def internal_gaps(pres):
    """Absent runs strictly inside the presence span of one slot: [(start, length)]."""
    idx = np.flatnonzero(pres)
    if idx.size < 2:
        return []
    seg = pres[idx[0]: idx[-1] + 1]
    d = np.diff(np.r_[1, seg.astype(np.int8), 1])
    starts = np.flatnonzero(d == -1)
    ends = np.flatnonzero(d == 1)
    return [(int(idx[0] + s), int(e - s)) for s, e in zip(starts, ends)]


def pct(x, qs=(50, 90, 99)):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {f"p{q}": np.nan for q in qs} | {"max": np.nan}
    return {f"p{q}": float(np.percentile(x, q)) for q in qs} | {"max": float(x.max())}


def in_box(P, L):
    """Inside either penalty area (the box is symmetric in y, so the orientation does not matter)."""
    x, y = P[..., 0], P[..., 1]
    return ((x <= BOX_DEPTH) | (x >= L - BOX_DEPTH)) & (y >= BOX_Y[0]) & (y <= BOX_Y[1])


def kin(P):
    """Finite differences at 25 Hz for one half, P (n, S, 2) metres. NaN where undefined.
    c = central speed at t, f = forward speed (t -> t+1) stored at t, b = backward (t-1 -> t),
    acc = |second difference| (m/s^2)."""
    n, S = P.shape[:2]
    c, f, b, acc = (np.full((n, S), np.nan) for _ in range(4))
    if n < 3:
        return dict(c=c, f=f, b=b, acc=acc)
    dn = np.linalg.norm((P[1:] - P[:-1]) * FPS, axis=-1)
    f[:-1] = dn
    b[1:] = dn
    c[1:-1] = np.linalg.norm((P[2:] - P[:-2]) * (FPS / 2), axis=-1)
    acc[1:-1] = np.linalg.norm((P[2:] - 2 * P[1:-1] + P[:-2]) * FPS ** 2, axis=-1)
    return dict(c=c, f=f, b=b, acc=acc)


def kinematic_summary(halves):
    """Pools the finite differences of all halves. Each half: dict P, prov, alive, dead."""
    keys = ("c", "f", "b", "acc", "prov", "alive", "dead")
    pool = {k: [] for k in keys}
    has_status = any(h.get("alive") is not None for h in halves)
    for h in halves:
        k = kin(h["P"])
        n, S = k["c"].shape
        for key in ("c", "f", "b", "acc"):
            pool[key].append(k[key].ravel())
        pool["prov"].append(h["prov"].ravel() if h.get("prov") is not None else np.full(n * S, np.nan))
        for key in ("alive", "dead"):
            v = h.get(key)
            pool[key].append(np.broadcast_to(v[:, None], (n, S)).ravel() if v is not None
                             else np.zeros(n * S, bool))
    A = {k: np.concatenate(v) for k, v in pool.items()}
    out = {}
    cs = A["c"][np.isfinite(A["c"])]
    for key, val in pct(cs, (50, 90, 99)).items():
        out[f"spd_{key}"] = val
    out["spd_gt12_pct"] = 100 * float(np.mean(cs > FAST))
    out["spd_gt50_n"] = int(np.sum(cs > 50))
    accs = A["acc"][np.isfinite(A["acc"])]
    for key, val in pct(accs, (50, 90, 99)).items():
        out[f"acc_{key}"] = val
    out["acc_gt50_pct"] = 100 * float(np.mean(accs > 50))
    prov = A["prov"]
    out["prov_n"] = int(np.isfinite(prov).sum())
    if out["prov_n"]:
        pv = prov[np.isfinite(prov)]
        for key, val in pct(pv, (50, 99)).items():
            out[f"prov_{key}"] = val
        out["prov_gt12_pct"] = 100 * float(np.mean(pv > FAST))
        for key in ("c", "f", "b"):
            pm = np.isfinite(prov) & np.isfinite(A[key])
            out[f"mad_prov_{key}"] = float(np.median(np.abs(prov[pm] - A[key][pm])))
            if key == "c":
                out["prov_minus_c_median"] = float(np.median(prov[pm] - A[key][pm]))
                out["corr_prov_c"] = float(np.corrcoef(prov[pm], A[key][pm])[0, 1])
        names = {"c": "central", "f": "forward", "b": "backward"}
        pv_all = prov[np.isfinite(prov)]
        out["prov_min"] = float(pv_all.min())
        ratio = prov[np.isfinite(prov) & np.isfinite(A["c"]) & (A["c"] > 1.0)] / A["c"][
            np.isfinite(prov) & np.isfinite(A["c"]) & (A["c"] > 1.0)]
        out["prov_over_c_p50_fast"] = float(np.median(ratio))  # only players moving > 1 m/s
        out["best_lag_form"] = names[min(("c", "f", "b"), key=lambda k: out[f"mad_prov_{k}"])]
    if has_status:
        for name, mask in (("alive", A["alive"]), ("dead", A["dead"])):
            v = A["c"][mask & np.isfinite(A["c"])]
            for key, val in pct(v, (50, 99)).items():
                out[f"{name}_spd_{key}"] = val
            out[f"{name}_gt12_pct"] = 100 * float(np.mean(v > FAST)) if v.size else np.nan
    return out


def snapshot(P):
    """Players on the pitch at one frame, P (S, 2): count, median and max distance to the centre."""
    ok = np.isfinite(P).all(-1)
    d = np.linalg.norm(P[ok] - CENTRE, axis=-1)
    return dict(n=int(ok.sum()), med_dist_centre=float(np.median(d)) if d.size else np.nan,
                n_within_10m=int((d <= 10).sum()), max_dist_centre=float(d.max()) if d.size else np.nan)


def analyse(halves, team, tw, L, W):
    """Source-agnostic measures. halves: list of dict(P (n,S,2) metres, prov, alive, dead, ball, refs).
    team (S,) 0/1, tw (S,) bool goalkeeper flag (None if unknown)."""
    S = team.shape[0]
    out = {}
    cnt, tcnt, out_pts, fin_pts, out2_pts = [], {0: [], 1: []}, 0, 0, 0
    gaps, gap_alive, runs_per, zero_runs = [], [], [], []
    nfin, nbox, ncentral = np.zeros(S), np.zeros(S), np.zeros(S)
    coinc_frames = sampled = ident = 0
    step_pairs = step_same = hold_runs5 = 0
    ball_nan = ball_n = 0
    ref_cnt = []
    n_refs = max((h["refs"].shape[1] for h in halves if h.get("refs") is not None), default=None)
    tw_own = tw_pres = 0
    total_frames = sum(h["P"].shape[0] for h in halves)
    sides = []
    for h in halves:
        P = h["P"]
        n = P.shape[0]
        pres = np.isfinite(P).all(-1)
        cnt.append(pres.sum(1))
        for t in (0, 1):
            tcnt[t].append(pres[:, team == t].sum(1))
        pts = P[pres]
        fin_pts += len(pts)
        out_pts += int(np.sum((pts[:, 0] < 0) | (pts[:, 0] > L) | (pts[:, 1] < 0) | (pts[:, 1] > W)))
        out2_pts += int(np.sum((pts[:, 0] < -2) | (pts[:, 0] > L + 2) | (pts[:, 1] < -2) | (pts[:, 1] > W + 2)))
        zero = pres.sum(1) == 0
        zero_runs += [b - a for a, b in runs_of(zero)]
        for s in range(S):
            r = runs_of(pres[:, s])
            if r:
                runs_per.append(len(r))
            g = internal_gaps(pres[:, s])
            gaps += [length for _, length in g]
            if h.get("alive") is not None:
                gap_alive += [bool(h["alive"][st]) for st, _ in g]
            else:
                gap_alive += [None] * len(g)
        # frozen positions: consecutive finite frames with exactly the same (x, y), in runs of >= 5
        if n > 1:
            both = pres[1:] & pres[:-1]
            same = both & np.all(P[1:] == P[:-1], axis=-1)
            step_pairs += int(both.sum())
            step_same += int(same.sum())
            for s in range(S):
                hold_runs5 += sum(1 for a, b in runs_of(same[:, s]) if b - a >= 5)
        nfin += pres.sum(0)
        box = in_box(P, L)
        nbox += (pres & box).sum(0)
        central = (P[..., 0] >= L / 3) & (P[..., 0] <= 2 * L / 3)
        ncentral += (pres & central).sum(0)
        # coincident slots (every 10th frame): two slots within 0.5 m, or identical (< 1 cm)
        sub = P[::10]
        for i0 in range(0, sub.shape[0], 2000):
            Q = sub[i0:i0 + 2000]
            iu = np.triu_indices(S, 1)
            d = np.linalg.norm(Q[:, iu[0]] - Q[:, iu[1]], axis=-1)
            coinc_frames += int(np.sum(np.any(d < 0.5, axis=1)))
            ident += int(np.sum(d < 0.01))
            sampled += Q.shape[0]
        if h.get("ball") is not None:
            bn = ~np.isfinite(h["ball"]).all(-1)
            ball_nan += int(bn.sum())
            ball_n += n
        if h.get("refs") is not None and h["refs"].shape[1] > 0:
            ref_cnt.append(np.isfinite(h["refs"]).all(-1).sum(1))
        if tw is not None:
            # orientation per half from the goalkeeper's mean x (defends the left goal if < 52.5 m)
            half_side = {}
            for t in (0, 1):
                cand = np.flatnonzero((team == t) & tw)
                if cand.size == 0:
                    continue
                s = cand[np.argmax(pres[:, cand].sum(0))]
                if pres[:, s].sum() == 0:
                    continue
                mx = float(np.nanmean(P[pres[:, s], s, 0]))
                side = "L" if mx < L / 2 else "R"
                own = (P[pres[:, s], s, 0] <= L / 3) if side == "L" else (P[pres[:, s], s, 0] >= 2 * L / 3)
                tw_own += int(own.sum())
                tw_pres += int(pres[:, s].sum())
                tm = float(np.nanmean(P[:, team == t][pres[:, team == t]][:, 0]))
                half_side[t] = (side, "L" if tm < L / 2 else "R", round(mx, 1), round(tm, 1))
            sides.append(half_side)
    # --- counts per frame
    c = np.concatenate(cnt)
    out["pitch_n_mean"] = float(c.mean())
    for q, v in zip((5, 50, 95), np.percentile(c, (5, 50, 95))):
        out[f"pitch_n_p{q}"] = float(v)
    out["pitch_n_min"], out["pitch_n_max"] = int(c.min()), int(c.max())
    out["pitch_n_eq22_pct"] = 100 * float(np.mean(c == 22))
    out["pitch_n_gt22_pct"] = 100 * float(np.mean(c > 22))
    out["pitch_n_zero_frames"] = int(np.sum(c == 0))
    for t in (0, 1):
        ct = np.concatenate(tcnt[t])
        out[f"team{t}_n_p50"] = float(np.median(ct))
        out[f"team{t}_n_max"] = int(ct.max())
    out["team_gt11_frames_pct"] = 100 * float(np.mean(np.maximum(np.concatenate(tcnt[0]),
                                                                 np.concatenate(tcnt[1])) > 11))
    out["zero_runs_ge25"] = int(sum(1 for r in zero_runs if r >= 25))
    out["zero_run_max_frames"] = int(max(zero_runs, default=0))
    # --- outside the pitch and missingness
    out["out_pitch_pct"] = 100 * out_pts / max(fin_pts, 1)
    out["out_pitch_2m_pct"] = 100 * out2_pts / max(fin_pts, 1)
    out["slots_with_data"] = int(np.sum(nfin > 0))
    out["slot_halves_with_data"] = len(runs_per)
    rp = np.asarray(runs_per)
    out["runs_per_slot_half_p50"] = float(np.median(rp)) if rp.size else np.nan
    out["runs_per_slot_half_max"] = int(rp.max()) if rp.size else 0
    out["single_run_pct"] = 100 * float(np.mean(rp == 1)) if rp.size else np.nan
    gl = np.asarray(gaps)
    out["gaps_n"] = int(gl.size)
    out["gaps_1frame_n"] = int(np.sum(gl == 1))
    out["gaps_2_24_n"] = int(np.sum((gl >= 2) & (gl < 25)))
    out["gaps_ge25_n"] = int(np.sum(gl >= 25))
    out["gap_s_p50"] = float(np.median(gl) / FPS) if gl.size else np.nan
    out["gap_s_p90"] = float(np.percentile(gl, 90) / FPS) if gl.size else np.nan
    out["gap_s_max"] = float(gl.max() / FPS) if gl.size else np.nan
    if any(a is not None for a in gap_alive):
        ge = [a for a, length in zip(gap_alive, gaps) if length >= 25]
        out["gaps_ge25_alive_n"] = int(sum(1 for a in ge if a))
        out["gaps_ge25_dead_n"] = int(sum(1 for a in ge if a is False))
    # --- goalkeeper geometry: share of present frames in the box, in the centre third
    ok = nfin >= MIN_FRAMES_GK
    frac_box = np.where(ok, nbox / np.maximum(nfin, 1), np.nan)
    frac_c = np.where(ok, ncentral / np.maximum(nfin, 1), np.nan)
    for t in (0, 1):
        idx = np.flatnonzero((team == t) & ok)
        if idx.size == 0:
            continue
        order = idx[np.argsort(-frac_box[idx])]
        out[f"team{t}_box_top1_pct"] = 100 * float(frac_box[order[0]])
        out[f"team{t}_box_top2_pct"] = 100 * float(frac_box[order[1]]) if order.size > 1 else np.nan
        out[f"team{t}_central_min_pct"] = 100 * float(np.min(frac_c[idx]))  # goalkeepers never enter it
        if tw is not None:
            out[f"team{t}_gk_argmax_is_TW"] = bool(tw[order[0]])
    if tw is not None:
        for t in (0, 1):
            tws = np.flatnonzero((team == t) & tw)
            out[f"team{t}_tw_slots"] = int(tws.size)
            if tws.size:
                s = tws[np.argmax(nfin[tws])]
                out[f"team{t}_tw_present_pct"] = 100 * float(nfin[s] / max(total_frames, 1))
                out[f"team{t}_tw_box_pct"] = 100 * float(nbox[s] / max(nfin[s], 1))
                out[f"team{t}_tw_central_pct"] = 100 * float(ncentral[s] / max(nfin[s], 1))
    if tw is not None and tw_pres:
        out["tw_own_third_pct"] = 100 * tw_own / tw_pres
        out["tw_halves_sides"] = " | ".join(
            f"H{i + 1} H:{s.get(0, ('-',))[0]} A:{s.get(1, ('-',))[0]}" for i, s in enumerate(sides))
        out["tw_side_team_agree_pct"] = 100 * float(np.mean(
            [v[0] == v[1] for s in sides for v in s.values()])) if sides else np.nan
        out["tw_sides_opposite"] = all(s.get(0, ("", ))[0] != s.get(1, ("", ))[0] for s in sides if 0 in s and 1 in s)
        swapped = [s[0][0] != sides[0][0][0] for s in sides[1:] if 0 in s and 0 in sides[0]]
        out["home_swaps_at_half"] = bool(swapped[0]) if swapped else None
    out["frozen_step_pct"] = 100 * step_same / max(step_pairs, 1)
    out["frozen_runs_ge5"] = int(hold_runs5)
    # --- coincident slots, ball, referees
    out["coinc_frames_pct"] = 100 * coinc_frames / max(sampled, 1)
    out["coinc_identical_pairs"] = int(ident)
    if ball_n:
        out["ball_nan_pct"] = 100 * ball_nan / ball_n
    if ref_cnt:
        rc = np.concatenate(ref_cnt)
        out["refs_present_mean"] = float(rc.mean())
        out["refs_present_max"] = int(rc.max())
    out["referee_slots"] = int(n_refs) if n_refs is not None else np.nan
    # --- kinematics
    out.update(kinematic_summary(halves))
    return out


def snapshots(halves):
    """Kick-off-like check: first and last frame of each half."""
    res = {}
    for i, h in enumerate(halves):
        res[f"h{i + 1}_first"] = snapshot(h["P"][0])
        res[f"h{i + 1}_last"] = snapshot(h["P"][-1])
    return res


# ----------------------------------------------------------------------------- DFL

def raw_ball_times(gid):
    """{GameSection: (N array, T ms array)} of the BALL FrameSets of the raw position XML.
    Reads line by line and stops once both ball sets are closed (the file is ~400 MB)."""
    path = os.path.join(DDIR, [f for f in os.listdir(DDIR) if f.startswith("DFL_04_03")
                               and f.endswith(f"DFL-MAT-{gid}.xml")][0])
    fs_ball = re.compile(r'<FrameSet GameSection="(\w+)"[^>]*TeamId="BALL"')
    fr = re.compile(r'<Frame N="(\d+)" T="([^"]+)"')
    out, cur, buf = {}, None, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("<FrameSet"):
                m = fs_ball.match(line)
                if m:
                    cur, buf = m[1], []
            elif cur is not None and line.startswith("<Frame "):
                m = fr.match(line)
                buf.append((int(m[1]), m[2]))
            elif cur is not None and line.startswith("</FrameSet"):
                n = np.array([b[0] for b in buf], np.int64)
                t = np.array([round(datetime.fromisoformat(b[1]).timestamp() * 1000) for b in buf], np.int64)
                out[cur] = (n, t)
                cur = None
                if len(out) == 2:
                    break
    return out


def dfl_timeline(gid, g, segs):
    raw = raw_ball_times(gid)
    res = {}
    names = ("firstHalf", "secondHalf")
    same = True
    n_steps_bad = t_steps_bad = t_steps = 0
    t_top = []
    for i, name in enumerate(names):
        N, T = raw[name]
        a, b = segs[i]
        same &= bool(np.array_equal(g.frame_n[a:b], N))
        dn, dt = np.diff(N), np.diff(T)
        n_steps_bad += int(np.sum(dn != 1))
        t_steps += dt.size
        t_steps_bad += int(np.sum(dt != 40))
        vals, cnts = np.unique(dt, return_counts=True)
        top = np.argsort(-cnts)[:3]
        t_top.append(", ".join(f"{vals[j]}ms x{cnts[j]}" for j in top))
        res[f"h{i + 1}_raw_frames"] = int(N.size)
        res[f"h{i + 1}_N_first_last"] = f"{N[0]}-{N[-1]}"
        res[f"h{i + 1}_T_first"] = datetime.fromtimestamp(T[0] / 1000).strftime("%H:%M:%S.%f")[:-3]
    res["loader_eq_raw_N"] = same
    res["N_steps_not1"] = n_steps_bad
    res["T_steps_not40_pct"] = 100 * t_steps_bad / max(t_steps, 1)
    res["T_steps_top"] = " | ".join(t_top)
    return res


def dfl_match(gid):
    g = load_game(gid)
    info, ev = g.info, g.events
    assert g.players.shape[0] == g.xy.shape[1]
    segs = segments(g.period)
    team = g.team.astype(int)
    tw = (g.players["position"].values == "TW")
    cards_red = 0
    for a in ev.loc[ev.type == "Caution", "attrs"]:
        vals = json.loads(a).values()
        cards_red += int(any("red" in str(v).lower() for v in vals))
    overview = dict(
        gid=gid, title=info["title"], competition=info["competition"], matchday=info["matchday"],
        result=info["result"], pitch=f"{info['pitch'][0]:g}x{info['pitch'][1]:g}",
        dur_h1_min=round(int(np.sum(g.period == 1)) / FPS / 60, 2),
        dur_h2_min=round(int(np.sum(g.period == 2)) / FPS / 60, 2),
        frames=int(len(g.period)), slots=int(g.xy.shape[1]),
        slots_with_data=int(np.isfinite(g.xy[..., 0]).any(0).sum()),
        subs=int((ev.type == "Substitution").sum()),
        lineups=f"{info['lineups'][0]} / {info['lineups'][1]}",
        red_cards_caution=cards_red, sending_off=int((ev.type == "SendingOff").sum()),
        player_not_sent_off=int((ev.type == "PlayerNotSentOff").sum()),
        goals_events=int(ev.subtype.str.contains("SuccessfulShot").sum()),
        referee_slots=int(g.referee.shape[1]),
        referee_frames_with_any=int(np.isfinite(g.referee[..., 0]).any(1).sum()),
    )
    timeline = dfl_timeline(gid, g, segs)
    halves = []
    for a, b in segs:
        k = dict(P=g.xy[a:b].astype(np.float64), prov=g.speed[a:b].astype(np.float64),
                 alive=(g.status[a:b] == 1), dead=(g.status[a:b] == 0),
                 ball=g.ball[a:b].astype(np.float64), refs=g.referee[a:b].astype(np.float64))
        halves.append(k)
    metrics = analyse(halves, team, tw, 105.0, 68.0)
    metrics.update(snapshots(halves))
    metrics.update({f"tl_{k}": v for k, v in timeline.items()})
    # 1 cm quantisation of the raw positions: share of finite x values on the 0.01 m grid
    xs = g.xy[..., 0][np.isfinite(g.xy[..., 0])].astype(np.float64)
    metrics["xy_on_1cm_grid_pct"] = 100 * float(np.mean(np.abs(xs * 100 - np.round(xs * 100)) < 1e-3))
    metrics["frames_h1"], metrics["frames_h2"] = (b - a for a, b in segs)
    metrics["ball_missing_pct"] = 100 * float(np.mean(~np.isfinite(g.ball).all(1)))
    metrics["players_unique"] = bool(g.players["person"].is_unique)
    del g, halves
    return overview, metrics


# ----------------------------------------------------------------------------- comparison sets

def bar_ath():
    tr = atd.load()
    halves = []
    for a, b in HALVES:
        halves.append(dict(P=tr.xy[a:b].astype(np.float64) * BAR_CAMPO,
                           prov=tr.velocidad[a:b].astype(np.float64),
                           ball=tr.balon[a:b].astype(np.float64) * BAR_CAMPO))
    team = np.asarray(tr.equipo, int)
    metrics = analyse(halves, team, None, BAR_CAMPO[0], BAR_CAMPO[1])
    metrics.update(snapshots(halves))
    metrics["frames_h1"], metrics["frames_h2"] = (b - a for a, b in HALVES)
    metrics["ball_missing_pct"] = 100 * float(np.mean(~np.isfinite(tr.balon).all(1)))
    metrics["referee_slots"] = 0
    return metrics


def metrica(gid):
    g = metrica_lib.load_game(gid)
    team = np.asarray(g.team, int)
    dead = getattr(g, "dead", None)
    halves = []
    for a, b in segments(g.period):
        k = dict(P=g.xy[a:b].astype(np.float64), ball=g.ball[a:b].astype(np.float64))
        if dead is not None:
            k["alive"] = ~np.asarray(dead[a:b], bool)
            k["dead"] = np.asarray(dead[a:b], bool)
        halves.append(k)
    metrics = analyse(halves, team, None, 105.0, 68.0)
    metrics.update(snapshots(halves))
    metrics["frames_h1"], metrics["frames_h2"] = (b - a for a, b in segments(g.period))
    metrics["ball_missing_pct"] = 100 * float(np.mean(~np.isfinite(g.ball).all(1)))
    metrics["referee_slots"] = 0
    return metrics


# ----------------------------------------------------------------------------- main

def main():
    overviews, cols = [], {}
    for gid in MATCHES:
        ov, m = dfl_match(gid)
        overviews.append(ov)
        cols[f"DFL {gid}"] = m
        print(f"done DFL {gid}", flush=True)
    cols["BAR-ATH"] = bar_ath()
    print("done BAR-ATH", flush=True)
    for gid in (1, 2, 3):
        cols[f"Metrica {gid}"] = metrica(gid)
        print(f"done Metrica {gid}", flush=True)

    ov = pd.DataFrame(overviews).set_index("gid")
    ov.to_csv(os.path.join(OUT_DIR, "dfl_tracking_overview.csv"))
    print("\n== DFL overview (per match)")
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60):
        print(ov.drop(columns=["title", "competition"]).T.to_string())
        print(ov[["title", "competition", "matchday"]].to_string())

    tab = pd.DataFrame(cols)
    dfl_cols = [c for c in tab.columns if c.startswith("DFL")]
    tab["DFL min"] = tab[dfl_cols].apply(pd.to_numeric, errors="coerce").min(axis=1)
    tab["DFL max"] = tab[dfl_cols].apply(pd.to_numeric, errors="coerce").max(axis=1)
    tab.to_csv(os.path.join(OUT_DIR, "dfl_tracking_metrics.csv"))
    order = [c for c in tab.columns if c not in ("BAR-ATH",) and not c.startswith("Metrica")
             and c not in ("DFL min", "DFL max")] + ["DFL min", "DFL max", "BAR-ATH",
                                                       "Metrica 1", "Metrica 2", "Metrica 3"]
    with pd.option_context("display.width", 400, "display.max_columns", 40, "display.max_rows", 500,
                           "display.float_format", lambda v: f"{v:.3g}"):
        print("\n== metrics (DFL per match, min/max over 7; BAR-ATH aggregate; Metrica)")
        print(tab[order].to_string())


if __name__ == "__main__":
    main()
