"""Statistics of the provider per-frame H/A/D labels of the DFL matches (label_hapd: H/A from
BallPossession, D from BallStatus == 0), compared with the BAR-ATH public GT window, the BAR-ATH
v6 predictions (scored halves) and the Metrica games (event-derived proxy GT, see note).

Measures: shares of H/A/D, spells (runs of H or A, D cuts a spell) per minute, duration percentiles
and histograms, flicker (short spells, direct H<->A changes vs changes through D), ping-pong,
D episodes (count, duration, very short D), and the BallPossession behaviour during D episodes.
Everything is per segment (each half / block of scored frames): spells never cross a half.

    uv run python scripts/explore/dfl_labels.py

Loads one DFL match at a time. Prints aggregates only (BAR-ATH rows are never printed raw).
Writes out/explore/dfl_eda/dfl_labels_per_match.csv (long format: dataset, unit, key, value).
"""
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from dfl_lib import MATCHES, load_game as load_dfl, label_hapd  # noqa: E402
import metrica_lib  # noqa: E402
import common  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "out", "explore", "dfl_eda")
V6 = os.path.join(ROOT, "out", "submission", "submission_v6.csv")
FPS = 25
METRICA_GIDS = [1, 2, 3]

SPELL_BINS = [0, 2, 5, 10, 30, np.inf]
SPELL_NAMES = ["lt2", "2to5", "5to10", "10to30", "gt30"]
D_BINS = [0, 3, 10, 30, 60, np.inf]
D_NAMES = ["lt3", "3to10", "10to30", "30to60", "gt60"]


def runs_of(lab):
    """Runs of a label array: start, end (exclusive), label."""
    cut = np.flatnonzero(lab[1:] != lab[:-1]) + 1
    st = np.r_[0, cut]
    en = np.r_[cut, len(lab)]
    return st, en, lab[st]


def blocks(mask):
    """[(start, stop)] of the True runs of a boolean mask."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


# ----------------------------------------------------------------------------- per-segment stats

def analyze(segs):
    """segs: list of (segment name, H/A/D char array). Returns raw counts and arrays of one dataset unit."""
    lab = np.concatenate([l for _, l in segs])
    m = {"n_total": len(lab), "n_alive": int((lab != "D").sum()), "n_D": int((lab == "D").sum()),
         "n_H": int((lab == "H").sum()), "n_A": int((lab == "A").sum())}
    seg_tot, seg_d, seg_h, seg_alive = Counter(), Counter(), Counter(), Counter()
    spell_frames, d_frames = [], []
    tr = Counter()
    pp_mid = pp_span = 0
    for name, l in segs:
        seg_tot[name] += len(l)
        seg_d[name] += int((l == "D").sum())
        seg_h[name] += int((l == "H").sum())
        seg_alive[name] += int((l != "D").sum())
        st, en, lb = runs_of(l)
        spl, gap = [], False
        for a, b, x in zip(st.tolist(), en.tolist(), lb.tolist()):
            if x == "D":
                d_frames.append(b - a)
                gap = True
            else:
                spl.append((a, b, x, gap))
                spell_frames.append(b - a)
                gap = False
        for i in range(1, len(spl)):
            _, _, x, g = spl[i]
            tr[f"{spl[i - 1][2]}D{x}" if g else "direct"] += 1
        for i in range(1, len(spl) - 1):
            a0, _, x0, _ = spl[i - 1]
            a1, b1, x1, g1 = spl[i]
            _, b2, x2, g2 = spl[i + 1]
            if g1 or g2 or x0 != x2:  # need a direct A-B-A
                continue
            if b1 - a1 < FPS:
                pp_mid += 1
            if b2 - a0 <= FPS:
                pp_span += 1
    m["seg_D_share"] = {k: seg_d[k] / seg_tot[k] for k in seg_tot}
    m["seg_H_of_alive"] = {k: seg_h[k] / seg_alive[k] for k in seg_tot}
    m["spell_frames"] = np.array(spell_frames)
    m["d_frames"] = np.array(d_frames)
    m["tr"] = dict(tr)
    m["pp_mid"], m["pp_span"] = pp_mid, pp_span
    return m


def derive(m):
    """Flat dict of scalars (one row per key) from analyze() output."""
    sp = m["spell_frames"] / FPS
    dd = m["d_frames"] / FPS
    tmin = m["n_total"] / FPS / 60
    amin = m["n_alive"] / FPS / 60
    n = len(sp)
    out = {"min_total": tmin, "min_alive": amin,
           "share_H": m["n_H"] / m["n_total"], "share_A": m["n_A"] / m["n_total"],
           "share_D": m["n_D"] / m["n_total"], "H_of_alive": m["n_H"] / m["n_alive"]}
    for k, v in m["seg_D_share"].items():
        out[f"D_share_{k}"] = v
    for k, v in m["seg_H_of_alive"].items():
        out[f"H_of_alive_{k}"] = v
    out["spells_per_min_total"] = n / tmin
    out["spells_per_min_alive"] = n / amin
    out["n_spells"] = n
    for p in (10, 25, 50, 75, 90):
        out[f"spell_p{p}_s"] = float(np.percentile(sp, p))
    hist_n = np.histogram(sp, SPELL_BINS)[0]
    hist_t = np.array([sp[(sp >= lo) & (sp < hi)].sum() for lo, hi in zip(SPELL_BINS[:-1], SPELL_BINS[1:])])
    for i, name in enumerate(SPELL_NAMES):
        out[f"spell_n_{name}"] = hist_n[i] / n
        out[f"spell_time_{name}"] = hist_t[i] / sp.sum()
    out["spell_lt5s"] = float((sp < 5).mean())
    for f in (5, 10, 25):
        out[f"spell_lt{f}f"] = float((m["spell_frames"] < f).mean())
    t = m["tr"]
    via = sum(t.get(k, 0) for k in ("HDA", "HDH", "ADH", "ADA"))
    bounds = t.get("direct", 0) + via
    out["bounds_direct"] = t.get("direct", 0) / bounds
    for k in ("HDA", "HDH", "ADH", "ADA"):
        out[f"via_{k}"] = t.get(k, 0) / max(via, 1)
    out["via_same_team"] = (t.get("HDH", 0) + t.get("ADA", 0)) / max(via, 1)
    out["pingpong_mid_lt1s_per_min"] = m["pp_mid"] / tmin
    out["pingpong_span_le1s_per_min"] = m["pp_span"] / tmin
    nd = len(dd)
    out["D_per_min"] = nd / tmin
    out["n_D_ep"] = nd
    for p in (10, 25, 50, 75, 90):
        out[f"D_p{p}_s"] = float(np.percentile(dd, p)) if nd else np.nan
    dh_n = np.histogram(dd, D_BINS)[0]
    dh_t = np.array([dd[(dd >= lo) & (dd < hi)].sum() for lo, hi in zip(D_BINS[:-1], D_BINS[1:])])
    for i, name in enumerate(D_NAMES):
        out[f"D_n_{name}"] = dh_n[i] / max(nd, 1)
        out[f"D_time_{name}"] = dh_t[i] / dd.sum() if nd else np.nan
    out["D_lt1s_count"] = int((m["d_frames"] < FPS).sum())
    out["D_lt5f_count"] = int((m["d_frames"] < 5).sum())
    return out


def fmt_row(d, keys):
    return " ".join(f"{d[k]:8.2f}" if isinstance(d[k], float) else f"{d[k]:>8}" for k in keys)


# ----------------------------------------------------------------- BallPossession during D episodes

def poss_stats(pairs):
    """pairs: [(poss array, label array)] per segment (DFL only). Counts episodes of D with a
    neighbour alive frame on both sides; where inside the episode BallPossession last changes."""
    c = Counter()
    frac = []
    for poss, lab in pairs:
        st, en, lb = runs_of(lab)
        for a, b, x in zip(st.tolist(), en.tolist(), lb.tolist()):
            if x != "D" or a == 0 or b >= len(lab):
                continue
            c["ep"] += 1
            c["D_frames"] += b - a
            switched = poss[a - 1] != poss[b]
            c["ep_switch"] += int(switched)
            c["ep_same"] += int(not switched)
            ch = np.flatnonzero(poss[a:b + 1] != poss[a - 1:b]) + a  # t in [a, b]
            c["changes_total"] += len(ch)
            c["changes_interior"] += int(((ch > a) & (ch < b)).sum())
            if len(ch) == 0:
                c["ep_no_change"] += 1
                continue
            c["ep_any_change"] += 1
            tl = ch[-1]
            cat = "start" if tl == a else ("restart" if tl == b else "interior")
            c[("sw_" if switched else "nosw_") + cat] += 1
            if switched and cat == "interior":
                frac.append((tl - a) / (b - a))
    return c, np.array(frac)


# ------------------------------------------------------------------------------ dataset loaders

def dfl_unit(gid):
    g = load_dfl(gid)
    lab = label_hapd(g)
    segs, pairs = [], []
    for p in (1, 2):
        mk = g.period == p
        segs.append((f"half{p}", lab[mk]))
        pairs.append((g.poss[mk], lab[mk]))
    info = {"result": str(g.info.get("result")), "title": g.info.get("title", "")}
    del g
    return segs, pairs, info


def metrica_unit(gid):
    g = metrica_lib.load_game(gid)
    codes = metrica_lib.possession_codes(g)  # 0/1 team, 2 dead, 3 outside play
    lab = np.array(list("HADX"))[codes]
    segs = []
    for p in (1, 2):
        sub = lab[g.period == p]
        for a, b in blocks(sub != "X"):
            segs.append((f"half{p}", sub[a:b]))
    del g
    return segs


def v6_unit():
    df = pd.read_csv(V6)
    end = max(int(df.frame.max()) + 1, max(b for _, b in common.HALVES))
    lab = np.full(end, "X", dtype="<U1")
    lab[df.frame.values.astype(int)] = df.label.values
    segs = []
    for i, (a, b) in enumerate(common.HALVES):
        sub = lab[a:b]
        for x, y in blocks(sub != "X"):
            segs.append((f"half{i + 1}", sub[x:y]))
    return segs


def gt_unit():
    codes = common.gt_codes()
    seg = np.array(list("HADX"))[codes[common.LO:common.HI]]
    return [("gt", seg[a:b]) for a, b in blocks(seg != "X")]


# -------------------------------------------------------------------------------------- main

def minmax(vals):
    vals = [v for v in vals if v == v]
    return f"{min(vals):.3f}-{max(vals):.3f}" if len(vals) > 1 else f"{vals[0]:.3f}"


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []  # long format for the CSV
    groups = {}  # dataset -> list of derived dicts (one per unit)

    def add(dataset, unit, m, extra=None):
        d = derive(m)
        groups.setdefault(dataset, []).append(d)
        for k, v in d.items():
            if isinstance(v, (int, float, np.floating)):
                rows.append((dataset, unit, k, float(v)))
        for k, v in (extra or {}).items():
            rows.append((dataset, unit, k, v))
        for k, v in m["tr"].items():
            rows.append((dataset, unit, f"tr_{k}", float(v)))
        rows.append((dataset, unit, "tr_pp_mid", float(m["pp_mid"])))
        rows.append((dataset, unit, "tr_pp_span", float(m["pp_span"])))
        return d

    # DFL: per match, one at a time
    poss_total = Counter()
    poss_frac = []
    per_match_info = {}
    for gid in MATCHES:
        segs, pairs, info = dfl_unit(gid)
        gposs = np.concatenate([p for p, _ in pairs])
        print(f"{gid} poss values {np.unique(gposs).tolist()} (missing=0 counted as A by label_hapd: "
              f"{int((gposs == 0).sum())} frames), label counts H/A/D "
              f"{[int((np.concatenate([l for _, l in segs]) == c).sum()) for c in 'HAD']}", flush=True)
        m = analyze(segs)
        d = add("DFL", gid, m)
        pc, fr = poss_stats(pairs)
        poss_total.update(pc)
        poss_frac.append(fr)
        for k, v in pc.items():
            rows.append(("DFL", gid, f"poss_{k}", float(v)))
        per_match_info[gid] = (info["result"], d)
        print(f"done {gid} {info['result']}", flush=True)
        del segs, pairs

    for gid in METRICA_GIDS:
        add("Metrica", f"g{gid}", analyze(metrica_unit(gid)))
    add("BAR-ATH v6", "v6", analyze(v6_unit()))
    add("BAR-ATH GT", "public window", analyze(gt_unit()))

    pd.DataFrame(rows, columns=["dataset", "unit", "key", "value"]).to_csv(
        os.path.join(OUT, "dfl_labels_per_match.csv"), index=False)

    # ---- comparison table: DFL and Metrica as min-max over units, BAR-ATH as single values
    keys = list(groups["DFL"][0].keys())
    cols = ["DFL", "Metrica", "BAR-ATH v6", "BAR-ATH GT"]
    print("\n== Comparison (DFL / Metrica: min-max over units; BAR-ATH: single value) ==")
    print(f"{'key':<28}" + "".join(f"{c:>20}" for c in cols))
    for k in keys:
        cells = []
        for c in cols:
            vals = [d[k] for d in groups[c] if isinstance(d.get(k), (int, float, np.floating))]
            if not vals or any(v != v for v in vals) and len(vals) == 1:
                cells.append("n/a")
                continue
            cells.append(minmax(vals) if len(vals) > 1 else f"{vals[0]:.3f}")
        print(f"{k:<28}" + "".join(f"{x:>20}" for x in cells))
    print(f"\nunits: DFL={len(groups['DFL'])}, Metrica={len(groups['Metrica'])}, v6=1 (2 halves), "
          f"GT=1 (window {common.LO}-{common.HI}, {(common.HI - common.LO) / FPS / 60:.1f} min)")

    # ---- final compact table
    print("\n== Final table: dataset | spells/min (total) | median spell s | % spells < 5 s | % time D | D/min | median D s ==")
    print(f"{'dataset':<14}{'spells/min':>14}{'median s':>14}{'%<5s':>14}{'%timeD':>14}{'D/min':>14}{'medD s':>14}")
    for c in cols:
        ds = groups[c]
        def cell(k, scale=1.0):
            vals = [d[k] * scale for d in ds]
            return minmax(vals) if len(vals) > 1 else f"{vals[0]:.2f}"
        print(f"{c:<14}{cell('spells_per_min_total'):>14}{cell('spell_p50_s'):>14}{cell('spell_lt5s', 100):>14}"
              f"{cell('share_D', 100):>14}{cell('D_per_min'):>14}{cell('D_p50_s'):>14}")

    # ---- raw boundary counts per unit (H<->A direct vs through D, ping-pong)
    print("\n== Raw boundary counts (direct H<->A vs through D; ping-pong = A-B-A with direct adjacency) ==")
    print(f"{'unit':<20}{'direct':>8}{'HDA':>6}{'HDH':>6}{'ADH':>6}{'ADA':>6}{'pp_mid':>8}{'pp_span':>9}")
    for r in sorted({(a, b) for a, b, _, _ in rows}, key=lambda x: (x[0], str(x[1]))):
        vals = {k: v for a, b, k, v in rows if (a, b) == r and k.startswith("tr_")}
        if not vals:
            continue
        print(f"{r[0] + ' ' + str(r[1]):<20}" + f"{int(vals.get('tr_direct', 0)):>8}"
              + "".join(f"{int(vals.get('tr_' + k, 0)):>6}" for k in ("HDA", "HDH", "ADH", "ADA"))
              + f"{int(vals['tr_pp_mid']):>8}{int(vals['tr_pp_span']):>9}")

    # ---- DFL per match: bonus table (possession vs result and half)
    print("\n== DFL per match: H share of alive time vs result (home:guest), per half ==")
    for gid in MATCHES:
        res, d = per_match_info[gid]
        print(f"{gid} result {res:>5}  H_of_alive {d['H_of_alive']:.3f}  "
              f"half1 {d['H_of_alive_half1']:.3f} half2 {d['H_of_alive_half2']:.3f}  "
              f"D_share half1 {d['D_share_half1']:.3f} half2 {d['D_share_half2']:.3f}")

    # ---- DFL: BallPossession during D
    pt = poss_total
    ep = pt["ep"]
    print("\n== DFL BallPossession during D episodes (pooled over 7 matches; episodes with alive frames on both sides) ==")
    print(f"episodes {ep}, D frames {pt['D_frames']}")
    print(f"  pre-team != post-team (switch through D): {pt['ep_switch']} ({100 * pt['ep_switch'] / ep:.1f}%), "
          f"same team: {pt['ep_same']} ({100 * pt['ep_same'] / ep:.1f}%)")
    print(f"  episodes with no poss change at all (incl. boundaries): {pt['ep_no_change']} "
          f"({100 * pt['ep_no_change'] / ep:.1f}%); with >=1 change: {pt['ep_any_change']}")
    sw = pt["ep_switch"]
    print(f"  switched episodes, where the LAST change happens: start {pt['sw_start']} "
          f"({100 * pt['sw_start'] / max(sw, 1):.1f}%), interior {pt['sw_interior']} "
          f"({100 * pt['sw_interior'] / max(sw, 1):.1f}%), restart {pt['sw_restart']} "
          f"({100 * pt['sw_restart'] / max(sw, 1):.1f}%)")
    print(f"  non-switched episodes with a change inside (flicker in D): start {pt['nosw_start']}, "
          f"interior {pt['nosw_interior']}, restart {pt['nosw_restart']}")
    print(f"  interior changes per 100 D frames: {100 * pt['changes_interior'] / pt['D_frames']:.2f}")
    fr = np.concatenate(poss_frac) if poss_frac else np.array([])
    if len(fr):
        h = np.histogram(fr, [0, .25, .5, .75, 1.0001])[0]
        print(f"  fraction of the episode where the last interior change happens (switched, interior): "
              f"quartiles n={h.tolist()} median={np.median(fr):.2f}")

    print("\nDone. CSV:", os.path.join(OUT, "dfl_labels_per_match.csv"))


if __name__ == "__main__":
    main()
