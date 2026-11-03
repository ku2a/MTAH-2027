"""KL1 (Suite K): fine per-frame labels for the 7 public DFL matches from ELASTIC-synced events.

Port of the PathCRF per-step possession logic (out/external/pathcrf/datatools/preprocess.py,
dataset.py) to pandas/numpy only (no kloppy, no rdp package): the synced event stream is aligned
to the ball trajectory (RDP simplification + DP alignment of events to ball touches), missing
touches are filled with the nearest player, and per-frame labels are built as

    control  : same player before and after the frame (self-loop in PathCRF)
    flight   : different players before/after (u -> v edge), flight_from = sender, flight_to = receiver
    out      : one of the nodes is an outside node (out / goal), flagged as out = 1

Frame mapping: the synced event frame_id is the DFL provider frame number N (10000.. first half,
100000.. second half), i.e. dfl_lib's g.frame_n. Checked: frame_id -> time reproduces the synced
mm:ss timestamp exactly. Players: synced player_id "home_7" / "away_2" = (team, ShirtNumber),
mapped to dfl_lib slots by (team, shirt).

Inputs : out/explore/kl1/synced_events_<gid>.csv (export of out/external/pathcrf/data/sportec_synced/
         <gid>.parquet; the project env has no pyarrow), scripts/explore/dfl_lib.py cache.
Outputs: out/explore/kl1/labels_<gid>.parquet (or .csv.gz if pyarrow is missing),
         out/explore/kl1/summary.csv (long format: gid, section, metric, value),
         out/explore/kl1/changes.csv (one row per provider H/A change).

    uv run python scripts/explore/kl1_fine_labels.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dfl_lib  # noqa: E402

OUT = os.path.join(dfl_lib.ROOT, "out", "explore", "kl1")
SYNCED_PARQUET = os.path.join(dfl_lib.ROOT, "out", "external", "pathcrf", "data", "sportec_synced")

# Constants from out/external/pathcrf/datatools/config.py
RDP_EPS = 0.5
RDP_MIN_ANGLE = 15.0
POSS_MAX_DIST = 5.0
PITCH_X, PITCH_Y = 105.0, 68.0
GAP_RDP = -10.0
GAP_EVENT = -10.0
REPEAT_PENALTY = -20.0
REPEAT_THRESHOLD = 50.0

# Our own choices for the analysis
GATE_HALF_WINDOW = 12   # frames: 0.5 s at 25 fps is 12.5 frames, we use |d| <= 12
SHORT_RUN_FRAMES = 50   # 2 s at 25 fps
OUTSIDE_PREFIXES = ("out", "goal")


# ----------------------------------------------------------------------------- synced events

def load_synced(gid):
    csv = os.path.join(OUT, f"synced_events_{gid}.csv")
    if os.path.exists(csv):
        return pd.read_csv(csv)
    return pd.read_parquet(os.path.join(SYNCED_PARQUET, f"{gid}.parquet"))  # needs pyarrow


# ----------------------------------------------------------------------------- episodes

def episode_ids(alive, fn, period):
    """Port of utils.label_frames_and_episodes: alive frames split when the gap between consecutive
    alive frames is >= 5 frames; each period restarts the split; dead frames get episode 0."""
    ep = np.zeros(len(alive), np.int64)
    nxt = 0
    for p in (1, 2):
        idx = np.flatnonzero((period == p) & alive)
        if idx.size == 0:
            continue
        fid = fn[idx]
        diffs = np.diff(fid, prepend=fid[0] - 5)
        ids = np.cumsum(diffs >= 5) + nxt
        ep[idx] = ids
        nxt = int(ids[-1])
    return ep


# ----------------------------------------------------------------------------- RDP + alignment

def rdp_iter(M, eps):
    """Ramer-Douglas-Peucker on rows of M (iterative), distance = point-to-line in n-d (as the rdp pkg)."""
    n = len(M)
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        s, e = stack.pop()
        if e - s < 2:
            continue
        a, b = M[s], M[e]
        P = M[s + 1:e]
        v = b - a
        nv = np.linalg.norm(v)
        if nv == 0:
            d = np.linalg.norm(P - a, axis=1)
        else:
            d = np.linalg.norm(np.cross(v, a - P), axis=1) / nv
        k = int(np.argmax(d))
        if d[k] > eps:
            m = s + 1 + k
            keep[m] = True
            stack.append((s, m))
            stack.append((m, e))
    return M[keep]


def simplify_trajectory(frame_id, xy):
    """Port of Preprocessor.simplify_trajectory. Returns (R, 3): frame_id, x, y."""
    M = np.column_stack([frame_id.astype(np.float64) * 1e-6, xy])
    pts = rdp_iter(M, RDP_EPS)
    dirs = np.diff(pts[:, 1:], axis=0)
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    dn = dirs / (norms + 1e-8)
    if len(dn) >= 2:
        cos = np.clip(np.sum(dn[:-1] * dn[1:], axis=1), -1.0, 1.0)
        change = np.flatnonzero(np.arccos(cos) >= np.deg2rad(RDP_MIN_ANGLE)) + 1
    else:
        change = np.array([], np.int64)
    keep = np.concatenate([[0], change, [len(pts) - 1]]).astype(np.int64)
    pts = pts[keep]
    pts[:, 0] = np.round(pts[:, 0] / 1e-6)
    return pts


def align_event_rdp(ev_xy, rd_xy):
    """Port of Preprocessor.align_event_rdp (DP over events x ball RDP points).
    Returns list of (event_pos or -1, rdp_pos or -1, move) in chronological order."""
    E, R = len(ev_xy), len(rd_xy)
    if E == 0:
        return [(-1, r, "left") for r in range(R)]
    if R == 0:
        return [(e, -1, "up") for e in range(E)]
    dists = np.linalg.norm(ev_xy[:, None, :] - rd_xy[None, :, :], axis=2)
    score = np.clip(100.0 * (1.0 - dists / POSS_MAX_DIST), -100.0, 100.0)
    score[dists >= POSS_MAX_DIST] = -1.0e9
    dp = np.zeros((E + 1, R + 1))
    tr = np.zeros((E + 1, R + 1), np.int8)
    dp[1:, 0] = GAP_EVENT * np.arange(1, E + 1)
    tr[1:, 0] = 1
    dp[0, 1:] = GAP_RDP * np.arange(1, R + 1)
    tr[0, 1:] = 2
    dpl, trl, sc = dp.tolist(), tr.tolist(), score.tolist()
    for i in range(1, E + 1):
        for j in range(1, R + 1):
            s = sc[i - 1][j - 1]
            diag = dpl[i - 1][j - 1] + s
            up_gap = dpl[i - 1][j] + GAP_EVENT
            left_gap = dpl[i][j - 1] + GAP_RDP
            up_match = -np.inf
            if s >= REPEAT_THRESHOLD:
                up_match = dpl[i - 1][j] + s + REPEAT_PENALTY
            if diag >= up_gap and diag >= left_gap and diag >= up_match:
                best, t = diag, 0
            elif up_match >= up_gap and up_match >= left_gap:
                best, t = up_match, 3
            elif up_gap >= left_gap:
                best, t = up_gap, 1
            else:
                best, t = left_gap, 2
            dpl[i][j] = best
            trl[i][j] = t
    rows = []
    i, j = E, R
    while i > 0 or j > 0:
        if i > 0 and j > 0 and trl[i][j] in (0, 3):
            t = trl[i][j]
            rows.append((i - 1, j - 1, "diag" if t == 0 else "repeat"))
            i -= 1
            if t == 0:
                j -= 1
        elif i > 0 and (j == 0 or trl[i][j] == 1):
            rows.append((i - 1, -1, "up"))
            i -= 1
        else:
            rows.append((-1, j - 1, "left"))
            j -= 1
    rows.reverse()
    return rows


def team_prefix(pid):
    if isinstance(pid, str) and pid[:4] in ("home", "away"):
        return pid[:4]
    return None


def detect_episode(ep_idx, ep_ev, fn, pos_of, ball, xy, slot_name, slots_by_team, all_slots):
    """Port of Preprocessor.detect_touches_episode. Returns DataFrame of touches (frame, player, etype, ev)."""
    pts = simplify_trajectory(fn[ep_idx], ball[ep_idx])
    rd_frame = pts[:, 0].astype(np.int64)
    rd_xy = pts[:, 1:]
    ev_frame = ep_ev["frame"].to_numpy(np.int64)
    ev_xy = ball[ep_ev["pos"].to_numpy(np.int64)]
    rows = []
    for e, r, _ in align_event_rdp(ev_xy, rd_xy):
        if e >= 0:
            rows.append((True, float(ep_ev["eidx"].iat[e]), int(ev_frame[e]), ep_ev["player"].iat[e],
                         ep_ev["spadl"].iat[e]))
        else:
            rows.append((False, np.nan, int(rd_frame[r]), None, None))
    T = pd.DataFrame(rows, columns=["ev", "eidx", "frame", "player", "etype"])
    tpos = np.array([pos_of[f] for f in T["frame"].to_numpy()], np.int64)
    T["bx"] = ball[tpos, 0]
    T["by"] = ball[tpos, 1]
    players = T["player"].to_numpy(object).copy()
    is_ev = T["ev"].to_numpy()
    frames = T["frame"].to_numpy()
    ev_rows = np.flatnonzero(is_ev)

    # Players for touches without an event: nearest player to the ball, within the team of the
    # surrounding events when they are the same team and close in time.
    for i in np.flatnonzero(~is_ev):
        cand = all_slots
        k = int(np.searchsorted(ev_rows, i))
        if 0 < k < len(ev_rows):
            pr, nx = ev_rows[k - 1], ev_rows[k]
            pf, nf = frames[pr], frames[nx]
            if frames[i] < pf + 5 or frames[i] > nf - 5:
                continue
            pt, nt = team_prefix(players[pr]), team_prefix(players[nx])
            if nf - pf < 50 and pt is not None and pt == nt:
                cand = slots_by_team[pt]
        P = xy[pos_of[frames[i]]][cand]
        ok = ~np.isnan(P[:, 0])
        if not ok.any():
            continue
        d = np.hypot(P[:, 0] - T["bx"].iat[i], P[:, 1] - T["by"].iat[i])
        d[~ok] = np.inf
        m = int(np.argmin(d))
        if d[m] >= POSS_MAX_DIST:
            continue
        players[i] = slot_name[cand[m]]

    T["player"] = players
    # Outside / goal: first touch after the last event that is off the pitch.
    if len(ep_ev):
        maxf = ev_frame.max()
        inside = T["bx"].between(1, PITCH_X - 1) & T["by"].between(1, PITCH_Y - 1)
        outp = T[(T["frame"] > maxf) & ~inside]
        if len(outp):
            oi = outp.index[0]
            shots = ep_ev[ep_ev["spadl"] == "shot"]
            last_ok = bool(shots["success"].iloc[-1]) if len(shots) else False
            T.loc[oi, "player"] = "goal" if last_ok else "out"
            T = T[T["frame"] <= T.at[oi, "frame"]].copy()

    T = T[T["player"].notna()].copy()
    T["_e"] = T["eidx"].fillna(np.inf)
    T = T.sort_values(["frame", "_e"]).drop(columns="_e").reset_index(drop=True)

    # Several events on the same frame: keep one, preferring the previous player.
    drop = []
    prev_player = None
    ev_only = T[T["ev"]]
    for _, grp in ev_only.groupby("frame", sort=False):
        grp = grp.sort_values("eidx")
        if len(grp) == 1:
            prev_player = grp["player"].iloc[-1]
            continue
        same = grp[grp["player"] == prev_player] if prev_player is not None else grp.iloc[0:0]
        if len(same):
            keep = same["eidx"].astype(float).idxmax()
        else:
            keep = grp["eidx"].astype(float).idxmax()
        drop.extend([i for i in grp.index if i != keep])
        prev_player = grp.loc[keep, "player"]
    if drop:
        T = T.drop(index=drop)

    none_type = T["etype"].isna()
    same_prev = T["player"].eq(T["player"].shift(1))
    same_next = T["player"].eq(T["player"].shift(-1))
    T = T[~(none_type & same_prev & same_next)]
    return T[["frame", "player", "etype", "ev"]].reset_index(drop=True)


# ----------------------------------------------------------------------------- helpers

def team_code(strs):
    s = pd.Series(strs, dtype=object).fillna("").astype(str)
    return np.where(s.str.startswith("home"), 0, np.where(s.str.startswith("away"), 1, -1)).astype(np.int8)


def is_outside(strs):
    s = pd.Series(strs, dtype=object).fillna("").astype(str)
    return s.str.startswith(OUTSIDE_PREFIXES).to_numpy()


def nearest_signed(anchor, arr):
    """anchor - arr[nearest], signed; NaN if arr is empty."""
    if len(arr) == 0:
        return np.nan
    j = int(np.searchsorted(arr, anchor))
    cands = [arr[k] for k in (j - 1, j) if 0 <= k < len(arr)]
    best = min(cands, key=lambda c: abs(anchor - c))
    return float(anchor - best)


def qstats(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return dict(n=0, median=np.nan, p25=np.nan, p75=np.nan, p10=np.nan, p90=np.nan)
    p = np.percentile(x, [10, 25, 50, 75, 90])
    return dict(n=int(x.size), median=p[2], p25=p[1], p75=p[3], p10=p[0], p90=p[4])


# ----------------------------------------------------------------------------- per match

def process(gid):
    G = dfl_lib.load_game(gid)
    fn = G.frame_n.astype(np.int64)
    N = len(fn)
    pos_of = {int(f): i for i, f in enumerate(fn)}
    ball = np.round(G.ball.astype(np.float64), 2)
    xy = G.xy.astype(np.float64)
    L, W = G.info["pitch"]
    if (L, W) != (PITCH_X, PITCH_Y):
        print(f"  WARNING {gid} pitch {L}x{W}, pathcrf constants assume 105x68")

    alive = G.status == 1
    ep = episode_ids(alive, fn, G.period)
    lab = dfl_lib.label_hapd(G)
    slot_name = np.array([f"{'home' if t == 0 else 'away'}_{s}" for t, s in zip(G.team, G.players["shirt"])],
                         dtype=object)
    names = pd.Series(slot_name)
    dup_names = int(names.duplicated().sum())
    slots_by_team = {"home": np.flatnonzero(G.team == 0), "away": np.flatnonzero(G.team == 1)}
    all_slots = np.arange(len(slot_name))

    # Events: frame_id -> our index; drop NaN frames (as pathcrf), events on dead frames are unused.
    syn = load_synced(gid)
    n_events_raw = len(syn)
    syn = syn.dropna(subset=["frame_id"]).reset_index(drop=True)
    n_nan_frame = n_events_raw - len(syn)
    syn["frame"] = syn["frame_id"].astype(np.int64)
    in_tr = syn["frame"].isin(pos_of.keys())
    n_not_in_tracking = int((~in_tr).sum())
    syn = syn[in_tr].copy()
    syn["pos"] = syn["frame"].map(pos_of).astype(np.int64)
    syn["ep"] = ep[syn["pos"].to_numpy()]
    n_dead_frame = int((syn["ep"] == 0).sum())
    syn = syn[syn["ep"] > 0].copy()
    syn["eidx"] = syn.index.astype(np.int64)
    syn["player"] = syn["player_id"].where(syn["player_id"].notna(), None)
    n_nan_player = int(syn["player_id"].isna().sum())
    syn["spadl"] = syn["spadl_type"]
    syn["success"] = syn["success"].astype(bool)

    # Touches per episode (port of detect_touches_episode), then merge with the frames.
    ep_groups = pd.Series(np.arange(N)).groupby(ep).indices
    touch_frames, touch_players, touch_ev = [], [], []
    n_touch = 0
    for e, sub in syn.groupby("ep"):
        ep_idx = ep_groups.get(int(e))
        if ep_idx is None or len(ep_idx) < 25:
            continue
        T = detect_episode(ep_idx, sub, fn, pos_of, ball, xy, slot_name, slots_by_team, all_slots)
        n_touch += len(T)
        touch_frames.append(T["frame"].to_numpy(np.int64))
        touch_players.append(T["player"].to_numpy(object))
        touch_ev.append(T["ev"].to_numpy(bool))
    if touch_frames:
        tf = np.concatenate(touch_frames)
        tp = np.concatenate(touch_players)
        te = np.concatenate(touch_ev)
    else:
        tf, tp, te = np.array([], np.int64), np.array([], object), np.array([], bool)
    tidx = np.array([pos_of[int(f)] for f in tf], np.int64)
    touch_at = pd.DataFrame({"idx": tidx, "player": tp, "ev": te})
    n_multi = int(touch_at["idx"].duplicated().sum())
    # Policy for frames with two touches (pathcrf would duplicate the row): keep the event touch, then the last.
    touch_at = touch_at.sort_values(["idx", "ev"]).drop_duplicates("idx", keep="last")
    touch_player = np.full(N, None, object)
    touch_player[touch_at["idx"].to_numpy()] = touch_at["player"].to_numpy(object)

    # Per-frame labels (port of merge_tracking_poss + dataset.py edge logic).
    kind = np.full(N, "dead", object)
    kind[ep > 0] = "none"
    poss = np.full(N, "", object)
    frm = np.full(N, "", object)
    to = np.full(N, "", object)
    for e, idx in ep_groups.items():
        if e == 0:
            continue
        arr = pd.Series(touch_player[idx], dtype=object)
        valid = np.flatnonzero(arr.notna().to_numpy())
        if valid.size == 0:
            continue
        prev = arr.ffill().to_numpy(object)
        nxt = arr.bfill().to_numpy(object)
        prev_ok = pd.notna(prev)
        nxt_ok = pd.notna(nxt)
        same = np.zeros(len(idx), bool)
        both = prev_ok & nxt_ok
        same[both] = prev[both] == nxt[both]
        ctrl = same.copy()
        first, last = valid[0], valid[-1]
        ctrl_val = np.where(same, prev, None).astype(object)
        ctrl_val[: first + 1] = arr.iat[first]
        ctrl_val[last:] = arr.iat[last]
        ctrl[: first + 1] = True
        ctrl[last:] = True
        fl = ~ctrl & prev_ok & nxt_ok
        c_idx = idx[ctrl]
        f_idx = idx[fl]
        kind[c_idx] = np.where(is_outside(ctrl_val[ctrl]), "out", "control")
        poss[c_idx] = ctrl_val[ctrl]
        kind[f_idx] = "flight"
        frm[f_idx] = prev[fl]
        to[f_idx] = nxt[fl]

    out_flag = (is_outside(poss) | is_outside(to)).astype(np.int8)
    team_poss = team_code(poss)
    team_frm = team_code(frm)
    team_to = team_code(to)
    ctrl_team = np.where(kind == "control", team_poss, np.where(kind == "flight", team_frm, -1)).astype(np.int8)

    # Flight segment starts and control segment starts (for Q1).
    fl_mask = kind == "flight"
    prev_fl = np.r_[False, fl_mask[:-1]]
    frm_prev = np.r_[None, frm[:-1]]
    to_prev = np.r_[None, to[:-1]]
    fl_start = fl_mask & (~prev_fl | (frm != frm_prev) | (to != to_prev))
    ct_mask = kind == "control"
    prev_ct = np.r_[False, ct_mask[:-1]]
    poss_prev = np.r_[None, poss[:-1]]
    ct_start = ct_mask & (~prev_ct | (poss != poss_prev))
    kick_frames = np.flatnonzero(fl_start)
    kick_team = team_frm[kick_frames]
    recv_frames = np.flatnonzero(ct_start)
    recv_team = team_poss[recv_frames]

    # Provider H/A runs.
    live = lab != "D"
    li = np.flatnonzero(live)
    lv = lab[li]
    chg = np.flatnonzero(lv[1:] != lv[:-1]) + 1
    anchors = li[chg]
    old_lab = lv[chg - 1]
    new_lab = lv[chg]
    direct = (li[chg] - li[chg - 1]) == 1
    old_run_end = li[chg - 1]

    # Controller-team changes (ELASTIC).
    dfi = np.flatnonzero(ctrl_team >= 0)
    dv = ctrl_team[dfi]
    cch = dfi[np.flatnonzero(dv[1:] != dv[:-1]) + 1]

    def near(a, arr, w=GATE_HALF_WINDOW):
        if len(arr) == 0:
            return False
        j = np.searchsorted(arr, a)
        for k in (j - 1, j):
            if 0 <= k < len(arr) and abs(arr[k] - a) <= w:
                return True
        return False

    gate_new = np.array([near(a, cch) for a in anchors], bool)
    gate_alt = np.array([near(a, cch) or near(b, cch) for a, b in zip(anchors, old_run_end)], bool)

    changes = []
    for k in range(len(anchors)):
        a = int(anchors[k])
        old_t = 0 if old_lab[k] == "H" else 1
        new_t = 1 - old_t
        kd = nearest_signed(a, kick_frames[kick_team == old_t])
        rd = nearest_signed(a, recv_frames[recv_team == new_t])
        changes.append(dict(gid=gid, anchor_frame=a, old=old_lab[k], new=new_lab[k], direct=bool(direct[k]),
                            gate_ok=bool(gate_new[k]), gate_alt_ok=bool(gate_alt[k]),
                            kick_diff=kd, recv_diff=rd))
    chg_df = pd.DataFrame(changes)

    # Short provider runs (Q2): maximal runs of the same H/A label (D breaks runs).
    cut = np.flatnonzero(lab[1:] != lab[:-1]) + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut, N]
    kick_set = kick_frames
    short = dict(total=0, no_own_touch=0, single_player=0, single_player_one_kick=0, multi_player=0)
    for s, e_ in zip(starts, ends):
        t = lab[s]
        if t == "D":
            continue
        short_run = (e_ - s) < SHORT_RUN_FRAMES
        if not short_run:
            continue
        short["total"] += 1
        own = 0 if t == "H" else 1
        sl = slice(s, e_)
        ctrl_players = set(poss[s:e_][(kind[sl] == "control") & (team_poss[sl] == own)])
        fl_players = set(frm[s:e_][(kind[sl] == "flight") & (team_frm[sl] == own)])
        players_run = ctrl_players | fl_players
        n_kicks = int(np.sum((kick_set >= s) & (kick_set < e_) & (kick_team == own)))
        if not players_run:
            short["no_own_touch"] += 1
        elif len(players_run) == 1:
            short["single_player"] += 1
            if n_kicks == 1:
                short["single_player_one_kick"] += 1
        else:
            short["multi_player"] += 1

    # Coverage (Q3) over live frames.
    lf = live
    cov = dict(
        control=float(np.mean(kind[lf] == "control")),
        flight=float(np.mean(kind[lf] == "flight")),
        out_node=float(np.mean(kind[lf] == "out")),
        neither=float(np.mean(kind[lf] == "none")),
    )

    # Labels file.
    labels = pd.DataFrame({
        "frame_idx": np.arange(N), "frame_n": fn, "period": G.period, "provider": lab,
        "episode": ep, "kind": kind, "possessor": poss, "possessor_team": team_poss,
        "flight_from": frm, "flight_from_team": team_frm, "flight_to": to, "flight_to_team": team_to,
        "controller_team": ctrl_team, "out": out_flag,
    })
    try:
        path = os.path.join(OUT, f"labels_{gid}.parquet")
        labels.to_parquet(path, index=False)
        label_file = path
    except ImportError:
        path = os.path.join(OUT, f"labels_{gid}.csv.gz")
        labels.to_csv(path, index=False, compression="gzip")
        label_file = path

    stats = dict(
        events_raw=n_events_raw, events_nan_frame=n_nan_frame, events_not_in_tracking=n_not_in_tracking,
        events_dead_frame=n_dead_frame, events_nan_player=n_nan_player, dup_roster_names=dup_names,
        touches=n_touch, frames_multi_touch=n_multi, n_live=int(live.sum()),
        n_changes=len(chg_df), n_changes_direct=int(direct.sum()),
        gate_pct=100 * chg_df["gate_ok"].mean() if len(chg_df) else np.nan,
        gate_direct_pct=100 * chg_df.loc[chg_df.direct, "gate_ok"].mean() if direct.any() else np.nan,
        gate_viaD_pct=100 * chg_df.loc[~chg_df.direct, "gate_ok"].mean() if (~direct).any() else np.nan,
        gate_alt_pct=100 * chg_df["gate_alt_ok"].mean() if len(chg_df) else np.nan,
        short=short, cov=cov, label_file=label_file,
    )
    print(f"  {gid}: events {n_events_raw} (nan frame {n_nan_frame}, not in tracking {n_not_in_tracking}, "
          f"dead {n_dead_frame}, nan player {n_nan_player}), touches {n_touch}, multi-touch frames {n_multi}, "
          f"dup roster names {dup_names}", flush=True)
    print(f"  {gid}: changes {len(chg_df)} gate {stats['gate_pct']:.1f}% (direct {stats['gate_direct_pct']:.1f}%, "
          f"via D {stats['gate_viaD_pct']:.1f}%), alt {stats['gate_alt_pct']:.1f}%", flush=True)
    return stats, chg_df


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, all_changes = [], []

    def put(gid, section, metric, value):
        rows.append(dict(gid=gid, section=section, metric=metric, value=value))

    for gid in dfl_lib.MATCHES:
        print(f"[{gid}]", flush=True)
        st, ch = process(gid)
        all_changes.append(ch)
        put(gid, "gate", "n_changes", st["n_changes"])
        put(gid, "gate", "n_changes_direct", st["n_changes_direct"])
        put(gid, "gate", "gate_pct_all", round(st["gate_pct"], 2))
        put(gid, "gate", "gate_pct_direct", round(st["gate_direct_pct"], 2))
        put(gid, "gate", "gate_pct_via_D", round(st["gate_viaD_pct"], 2))
        put(gid, "gate", "gate_pct_alt_anchor", round(st["gate_alt_pct"], 2))
        put(gid, "coverage", "pct_live_control", round(100 * st["cov"]["control"], 2))
        put(gid, "coverage", "pct_live_flight", round(100 * st["cov"]["flight"], 2))
        put(gid, "coverage", "pct_live_out_node", round(100 * st["cov"]["out_node"], 2))
        put(gid, "coverage", "pct_live_neither", round(100 * st["cov"]["neither"], 2))
        for k, v in st["short"].items():
            put(gid, "short_runs_lt2s", k, v)
        put(gid, "qc", "events_nan_frame", st["events_nan_frame"])
        put(gid, "qc", "events_not_in_tracking", st["events_not_in_tracking"])
        put(gid, "qc", "events_dead_frame", st["events_dead_frame"])
        put(gid, "qc", "events_nan_player", st["events_nan_player"])
        put(gid, "qc", "touches", st["touches"])
        put(gid, "qc", "frames_multi_touch", st["frames_multi_touch"])
        put(gid, "qc", "dup_roster_names", st["dup_roster_names"])
        put(gid, "qc", "labels_file", st["label_file"])

    chg = pd.concat(all_changes, ignore_index=True)
    chg.to_csv(os.path.join(OUT, "changes.csv"), index=False)

    # Pooled statistics over all matches (Q1 and gate).
    for scope, sub in [("ALL", chg)] + [(g, chg[chg.gid == g]) for g in dfl_lib.MATCHES]:
        for col, name in [("kick_diff", "kick"), ("recv_diff", "reception")]:
            for k, v in qstats(sub[col].to_numpy()).items():
                put(scope, f"Q1_provider_change_minus_{name}", k, v if k == "n" else round(float(v), 1))
        both = sub.dropna(subset=["kick_diff", "recv_diff"])
        closer = (both["recv_diff"].abs() < both["kick_diff"].abs()).mean() if len(both) else np.nan
        put(scope, "Q1_provider_change", "pct_closer_to_reception_than_kick", round(100 * closer, 1))
    put("ALL", "gate", "gate_pct_all", round(100 * chg["gate_ok"].mean(), 2))
    put("ALL", "gate", "n_changes", len(chg))

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(OUT, "summary.csv"), index=False)

    # Compact printout.
    print("\n== Gate (provider H/A change vs ELASTIC controller-team change within +-12 frames) ==")
    g_tab = summary[(summary.section == "gate") & summary.metric.isin(["n_changes", "gate_pct_all",
                                                                        "gate_pct_direct", "gate_pct_via_D"])]
    print(g_tab.pivot_table(index="gid", columns="metric", values="value", aggfunc="first").to_string())
    print("\n== Q1 (frames; provider change minus nearest kick by losing team / nearest reception by gaining team) ==")
    q1 = summary[summary.section.str.startswith("Q1")]
    print(q1.pivot_table(index=["gid"], columns=["section", "metric"], values="value",
                         aggfunc="first").T.to_string())
    print("\n== Q2 (provider H/A runs < 2 s) ==")
    print(summary[summary.section == "short_runs_lt2s"].pivot_table(index="gid", columns="metric",
                                                                    values="value", aggfunc="first").to_string())
    print("\n== Q3 (live frames, % of frames) ==")
    print(summary[summary.section == "coverage"].pivot_table(index="gid", columns="metric", values="value",
                                                            aggfunc="first").to_string())


if __name__ == "__main__":
    main()
