"""KI0: do tracking slots keep their identity when a player leaves the frame and comes back?

Question for the player-imputation model: if a player re-enters the tactical camera under a different
slot, "last seen position of that player" imputation is not possible and imputation must be slot-agnostic.

Sources compared (all on the graded play frames, positions in metres):
  barath_raw   BAR-ATH tracking as loaded by atd.load(), no fix
  barath_gk    BAR-ATH after gklib.clean_goalkeepers, the path used by scripts/make_submission.py (exp-054)
  dfl_clean    DFL/IDSSE 7 matches, true identities, smoothed as in exp068 (reference, no degradation)
  dfl_deg      the same DFL matches degraded with deadlib.truncate_like, seeds 1000+i, BAR-ATH visible counts
               (exp068 recipe; DFL identities are true, so re-appearance jumps there are real movement)

Measures (aggregate only; nothing per frame or per coordinate is printed):
  1  distinct slots per team, simultaneous slots per team per frame, % frames with > 11 slots of a team
  2  per slot: appearance segments and presence time; distribution of gap lengths
  3  re-appearance after a gap: distance last-seen -> first-re-seen, implied speed, by gap bin
  4  slot team consistency under clean_goalkeepers (atd team labels are static per slot; the GK fix moves
     positions between GK slots, so the measure is the share of slots/frames whose content changed)
  5  births (segment starts) that match a recent death (segment end <= 5 s earlier, <= 5 m away) of a
     DIFFERENT slot of the same team
  6  visible players per play frame

Percentiles are suppressed (NaN) when a group has fewer than 20 items.

    OMP_NUM_THREADS=2 systemd-run --user --scope -q -p MemoryMax=1500M -p MemorySwapMax=0 \
        uv run python scripts/explore/ki0_barath_id_continuity.py
"""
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

import featlib  # noqa: E402
import gklib  # noqa: E402
import dfl_lib  # noqa: E402
import exp057_dfl_inputs as e57  # noqa: E402
from deadlib import truncate_like  # noqa: E402
from exp026_v5 import barath_inputs  # noqa: E402
from mtah_2027 import atd  # noqa: E402
from mtah_2027.periods import detect_periods  # noqa: E402
from whistle_detect import detect  # noqa: E402

FPS = 25
MIN_N = 20
EDGE = 10 * FPS          # births/deaths within 10 s of a half boundary are kick-off/stoppage artefacts
WIN = 5 * FPS            # "recent" death: <= 5 s before the birth
MATCH_M = 5.0            # metres
MAX_SPEED = 8.0          # m/s, implausible for a player
GAP_BINS = [(0, 1, "<1s"), (1, 5, "1-5s"), (5, 20, "5-20s"), (20, np.inf, ">20s")]
OUT = os.path.join(ROOT, "out", "explore", "ki0")
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def pct(x, qs=(5, 50, 95)):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < MIN_N:
        return {q: np.nan for q in qs}
    return {q: float(np.percentile(x, q)) for q in qs}


def runs(mask):
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def segments(xy, pid):
    """Appearance segments per slot on play frames: rows (slot, start, end_excl), first and last position."""
    fin = np.isfinite(xy[..., 0]) & (pid >= 0)[:, None]
    parts = []
    for j in range(xy.shape[1]):
        a, b = runs(fin[:, j])
        parts.append(np.column_stack([np.full(len(a), j), a, b]))
    seg = np.concatenate(parts).astype(np.int64)
    first = xy[seg[:, 1], seg[:, 0]].astype(np.float64)
    last = xy[seg[:, 2] - 1, seg[:, 0]].astype(np.float64)
    return seg, first, last


def measure(xy, team, pid):
    """Per-match raw measurements; aggregation across matches happens in summarise()."""
    play = pid >= 0
    fin_play = np.isfinite(xy[..., 0]) & play[:, None]
    m = dict(team_frames={}, distinct={}, slots={}, births={}, deaths={})
    for t in (0, 1):
        sl = np.flatnonzero(team == t)
        m["team_frames"][t] = fin_play[:, sl].sum(1)[play]
        m["distinct"][t] = int(fin_play[:, sl].any(0).sum())
        m["slots"][t] = len(sl)
    m["visible"] = fin_play.sum(1)[play]

    seg, first, last = segments(xy, pid)
    slot, st, en = seg[:, 0], seg[:, 1], seg[:, 2]
    nseg = np.bincount(slot, minlength=xy.shape[1])
    m["nseg"] = nseg[nseg > 0]
    m["presence_s"] = (np.bincount(slot, weights=en - st, minlength=xy.shape[1]) / FPS)[nseg > 0]

    # gaps: consecutive segments of one slot inside the same half
    same = slot[:-1] == slot[1:]
    ok = same & (pid[en[:-1] - 1] == pid[st[1:]])
    gap = (st[1:] - en[:-1])[ok]
    dist = np.hypot(*(first[1:] - last[:-1])[ok].T)
    m["gap_s"] = gap / FPS
    m["gap_dist"] = dist
    m["gap_speed"] = dist / (gap / FPS)

    # births / deaths away from half boundaries
    pid_first = np.array([np.flatnonzero(pid == k)[0] for k in (0, 1)])
    pid_last = np.array([np.flatnonzero(pid == k)[-1] for k in (0, 1)])
    last_idx = en - 1
    birth_ok = (st - pid_first[pid[st]]) >= EDGE
    death_ok = (pid_last[pid[last_idx]] - last_idx) >= EDGE
    for t in (0, 1):
        is_t = team[slot] == t
        bi = np.flatnonzero(is_t & birth_ok)
        di = np.flatnonzero(is_t & death_ok)
        sd = di[np.argsort(last_idx[di], kind="stable")]
        dl = last_idx[sd]
        matched = 0
        for b in bi:
            f = st[b]
            lo = np.searchsorted(dl, f - WIN, side="left")
            hi = np.searchsorted(dl, f, side="right")
            if hi <= lo:
                continue
            cand = sd[lo:hi]
            cand = cand[(slot[cand] != slot[b]) & (pid[st[b]] == pid[last_idx[cand]])]
            if cand.size and (np.hypot(*(last[cand] - first[b]).T) <= MATCH_M).any():
                matched += 1
        m["births"][t] = (len(bi), matched)
        m["deaths"][t] = len(di)
    return m


def summarise(name, ms):
    rows = []

    def add(sec, metric, key, val, n=np.nan):
        rows.append(dict(source=name, section=sec, metric=metric, key=key, value=val, n=n))

    # 1 slots per team, simultaneous presence
    for t, lab in ((0, "local"), (1, "visitor")):
        add(1, "slots_in_file", lab, sum(m["slots"][t] for m in ms))
        add(1, "distinct_slots_on_play", lab, sum(m["distinct"][t] for m in ms))
        cnt = np.concatenate([m["team_frames"][t] for m in ms])
        for q, v in pct(cnt).items():
            add(1, "simultaneous_slots_pct", f"{lab} p{q}", v, len(cnt))
        add(1, "pct_frames_gt11", lab, 100 * np.mean(cnt > 11), len(cnt))
        add(1, "max_simultaneous", lab, int(cnt.max()), len(cnt))

    # 2 per slot segments and presence; gap length distribution
    nseg = np.concatenate([m["nseg"] for m in ms])
    pres = np.concatenate([m["presence_s"] for m in ms])
    gap_s = np.concatenate([m["gap_s"] for m in ms])
    for q, v in pct(nseg).items():
        add(2, "segments_per_slot_pct", f"p{q}", v, len(nseg))
    for q, v in pct(pres).items():
        add(2, "presence_s_per_slot_pct", f"p{q}", v, len(pres))
    for q, v in pct(gap_s).items():
        add(2, "gap_s_pct", f"p{q}", v, len(gap_s))
    for lo, hi, lab in GAP_BINS:
        add(2, "gaps_in_bin_pct", lab, 100 * np.mean((gap_s >= lo) & (gap_s < hi)), len(gap_s))

    # 3 re-appearance jumps by gap bin
    gd = np.concatenate([m["gap_dist"] for m in ms])
    gv = np.concatenate([m["gap_speed"] for m in ms])
    for lo, hi, lab in GAP_BINS:
        sel = (gap_s >= lo) & (gap_s < hi)
        n = int(sel.sum())
        d, v = pct(gd[sel], (50, 90)), pct(gv[sel], (50, 90))
        add(3, "reappear_dist_m_p50", lab, d[50], n)
        add(3, "reappear_dist_m_p90", lab, d[90], n)
        add(3, "reappear_speed_mps_p50", lab, v[50], n)
        add(3, "reappear_speed_mps_p90", lab, v[90], n)
        add(3, "pct_speed_gt_8mps", lab, 100 * np.mean(gv[sel] > MAX_SPEED) if n >= MIN_N else np.nan, n)

    # 5 births matching a recent death of a different slot of the same team
    for t, lab in ((0, "local"), (1, "visitor"), (None, "both")):
        if t is None:
            nb = sum(m["births"][0][0] + m["births"][1][0] for m in ms)
            mb = sum(m["births"][0][1] + m["births"][1][1] for m in ms)
            nd = sum(m["deaths"][0] + m["deaths"][1] for m in ms)
        else:
            nb = sum(m["births"][t][0] for m in ms)
            mb = sum(m["births"][t][1] for m in ms)
            nd = sum(m["deaths"][t] for m in ms)
        add(5, "births", lab, nb)
        add(5, "deaths", lab, nd)
        add(5, "pct_births_matching_recent_other_death", lab,
            100 * mb / nb if nb >= MIN_N else np.nan, nb)

    # 6 visible players per play frame
    vis = np.concatenate([m["visible"] for m in ms])
    add(6, "visible_per_play_frame_mean", "all", float(vis.mean()), len(vis))
    for q, v in pct(vis).items():
        add(6, "visible_per_play_frame_pct", f"p{q}", v, len(vis))
    return rows


def gk_changes(tr, tr_c, pid):
    """Measure 4: share of slots/frames whose positions were changed by clean_goalkeepers."""
    a = tr.metros(tr.xy)
    b = tr_c.metros(tr_c.xy)
    diff = ~((a == b) | (np.isnan(a) & np.isnan(b)))
    diff = diff.any(-1)
    play = pid >= 0
    slot_any = diff.any(0)
    rows = [dict(source="barath_gk", section=4, metric="slots_with_any_change_pct", key="all",
                 value=100 * slot_any.mean(), n=len(slot_any)),
            dict(source="barath_gk", section=4, metric="slots_with_any_change_n", key="all",
                 value=int(slot_any.sum()), n=len(slot_any)),
            dict(source="barath_gk", section=4, metric="play_frames_with_change_pct", key="all",
                 value=100 * diff[play].any(1).mean(), n=int(play.sum())),
            dict(source="barath_gk", section=4, metric="slot_play_frames_changed_pct", key="all",
                 value=100 * diff[play].mean(), n=int(play.sum())),
            dict(source="barath_gk", section=4, metric="team_label_changes_pct", key="atd equipo (static)",
                 value=0.0, n=len(slot_any))]
    return rows


def load_barath():
    tr = featlib.load_tracking()
    ev = detect(25)
    whistles = ev[(ev.max_contrast >= 35) & (ev.max_harm >= 20) & (ev.dur_s >= 0.4)].frame.values
    periods = detect_periods(tr.metros(tr.xy), tr.velocidad, tr.equipo, tuple(atd.CAMPO), whistles)
    log("periods detected, half durations (min): " + ", ".join(f"{(b - a) / FPS / 60:.1f}" for a, b in periods))
    # same as make_submission: the shared exploration code reads these module globals
    featlib.PLAY = periods
    featlib.HALVES = periods
    tr_c, _, gk_stats = gklib.clean_goalkeepers(tr, periods)
    log(f"GK cleaning stats (counts only): {gk_stats}")
    pid = np.full(tr.n_frames, -1, np.int8)
    for k, (a, b) in enumerate(periods):
        pid[a:b] = k
    return tr, tr_c, pid, periods


def load_dfl(gid, i, degraded):
    g = dfl_lib.load_game(gid)
    pid = np.where(np.isin(g.period, (1, 2)), g.period - 1, -1).astype(np.int8)
    xy = e57.smooth_players(g.xy)
    if degraded:
        _, counts = barath_inputs()
        xy = truncate_like(xy, np.asarray(counts), block=250, rng=np.random.default_rng(1000 + i))
    return xy, g.team.astype(np.int8), pid


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    os.makedirs(OUT, exist_ok=True)

    tr, tr_c, pid, periods = load_barath()
    log(f"BAR-ATH: {tr.n_frames} frames, {tr.n_slots} slots")
    team = tr.equipo.astype(np.int8)
    raw_xy = tr.metros(tr.xy)
    m_raw = measure(raw_xy, team, pid)
    del raw_xy
    log("barath_raw measured")
    gk_xy = tr_c.metros(tr_c.xy)
    m_gk = measure(gk_xy, team, pid)
    del gk_xy
    log("barath_gk measured")
    gk_rows = gk_changes(tr, tr_c, pid)
    del tr, tr_c
    gc_pid = pid
    dfl_clean, dfl_deg = [], []
    for i, gid in enumerate(dfl_lib.MATCHES):
        xy, team_d, pid_d = load_dfl(gid, i, degraded=False)
        dfl_clean.append(measure(xy, team_d, pid_d))
        del xy
        xy, team_d, pid_d = load_dfl(gid, i, degraded=True)
        dfl_deg.append(measure(xy, team_d, pid_d))
        del xy
        log(f"DFL match {i + 1}/{len(dfl_lib.MATCHES)} measured")

    rows = []
    rows += summarise("barath_raw", [m_raw])
    rows += summarise("barath_gk", [m_gk])
    rows += gk_rows
    rows += summarise("dfl_clean", dfl_clean)
    rows += summarise("dfl_deg", dfl_deg)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "summary.csv"), index=False)

    wide = df.assign(cell=df.value.map(lambda v: "" if pd.isna(v) else (f"{v:.2f}" if isinstance(v, float) else str(v))))
    for sec in sorted(df.section.unique()):
        part = wide[wide.section == sec]
        table = part.pivot_table(index=["metric", "key"], columns="source", values="cell", aggfunc="first",
                                 sort=False)
        print(f"\n== section {sec} ==")
        print(table.to_string())
    log(f"wrote {os.path.join(OUT, 'summary.csv')}")


if __name__ == "__main__":
    main()
