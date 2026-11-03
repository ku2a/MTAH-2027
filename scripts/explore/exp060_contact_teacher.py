"""exp-060 (XG2): a geometric contact teacher that reproduces the DFL provider possession label.

Teacher (per frame, per half): team k "takes" the ball when its closest player is within r m for k
consecutive frames. Optional: the team must also be strictly closer than the closest opponent, and the
ball-player relative speed (closest player of that team, smoothed positions) must be below v_max m/s.
The label switches to a team at the frame its run reaches k frames (confirmation) and stays with it
until the other team takes the ball (hysteresis; a loose ball keeps the last team). If both teams are
confirmed on the same frame, the nearest team wins.

Grid: r in {0.75, 1, 1.25, 1.5, 2} m, k in {1, 3, 6, 12} frames, closer in {False, True},
v_max in {None, 3, 6} m/s: 120 teachers. Reference teachers come from featlib.timed_team_labels (reused,
not reimplemented): base (12 fr / 1.5 m, exp-003), mid (12 fr / 1.5 m, halfway release-ctrl) and mid
(6 fr / 1.0 m, the CONTEXT parameters; featlib's CTRL_DIST / CTRL_FRAMES are overridden for that call).

Metrics, on alive frames (reference code < 2) unless stated:
  agree      frame agreement with the reference team (unlabelled frames count as wrong)
  coverage   share of alive frames with a label
  delay      provider switch -> nearest teacher switch to the same team within +-50 frames (frames)
  unmatched  share of provider switches without such a match
  spellF1    official spell F1 of the prediction (teacher team on alive frames, 2 on dead frames,
             X forward-filled); pm.spell_scores is the scorer's function, no bootstrap
  recall     provider spells recalled (IoU >= 0.5 with a teacher spell of the same team) by duration

DFL: selection on DFL-tune (5 matches), report DFL-test (2). Metrica: transfer of the best DFL-tune teacher
and of the references (GT = official_style_gts "cross").

    OMP_NUM_THREADS=2 uv run python scripts/explore/exp060_contact_teacher.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from itertools import product  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dfl_lib  # noqa: E402
import featlib  # noqa: E402
from common import pm  # noqa: E402
from metrica_lib import load_game as load_metrica  # noqa: E402
from rv03_metrica_official_gt import official_style_gts  # noqa: E402

FPS = 25
OUT = os.path.join(ROOT, "out", "explore", "exp060")
TUNE = ("J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9")
TEST = ("J03WMX", "J03WN1")
METRICA = (1, 2, 3)
GRID_R = (0.75, 1.0, 1.25, 1.5, 2.0)
GRID_K = (1, 3, 6, 12)
GRID_C = (False, True)
GRID_V = (None, 3.0, 6.0)
SW_WIN = 50  # frames: provider switch -> teacher switch matching window
REFS = ("base_12f_1.5m", "mid_12f_1.5m", "mid_6f_1.0m")
T0 = time.time()
assert pm.X == 3


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ----------------------------------------------------------------------------- per-match features
def period_slices(period):
    """[(a, b)) of every contiguous run of one positive period value."""
    n = len(period)
    cut = np.flatnonzero(np.diff(period) != 0) + 1
    starts, ends = np.r_[0, cut], np.r_[cut, n]
    return [(int(a), int(b)) for a, b in zip(starts, ends) if period[a] > 0]


def features(xy, team, ball, period):
    """Team distances to the ball, closest-player relative speed (m/s) from smoothed positions."""
    n, s = xy.shape[:2]
    xy = xy.astype(np.float32)
    ball = ball.astype(np.float32)
    d = np.linalg.norm(xy - ball[:, None, :], axis=-1)
    d = np.where(np.isfinite(d), d, np.inf).astype(np.float32)
    dteam = np.full((n, 2), np.inf, np.float32)
    slot = np.zeros((n, 2), np.int64)
    for k in (0, 1):
        cols = np.flatnonzero(team == k)
        sub = d[:, cols]
        a = sub.argmin(1)
        dteam[:, k] = sub[np.arange(n), a]
        slot[:, k] = cols[a]
    flat = np.concatenate([xy.reshape(n, -1), ball], 1)
    sm = pd.DataFrame(flat).rolling(5, center=True, min_periods=1).mean().values
    vb = np.gradient(sm[:, -2:], 1 / FPS, axis=0)
    vp = np.gradient(sm[:, :-2].reshape(n, s, 2), 1 / FPS, axis=0)
    rel = np.stack([np.linalg.norm(vb - vp[np.arange(n), slot[:, k]], axis=1) for k in (0, 1)], 1)
    return dict(n=n, dteam=dteam, rel=rel.astype(np.float32), period=period.astype(np.int8),
                periods=period_slices(period), vis=np.isfinite(ball).all(1))


def runs_bool(mask):
    m = np.concatenate(([0], mask.astype(np.int8), [0]))
    d = np.diff(m)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)  # starts, exclusive ends


# ----------------------------------------------------------------------------- teachers
def contact_teacher(F, r, k, closer, vmax):
    """Hysteresis teacher on the contact rule (vectorised; runs confirmed at start + k - 1)."""
    d = F["dteam"]
    n = F["n"]
    conf = [np.zeros(n, bool), np.zeros(n, bool)]
    for t in (0, 1):
        c = d[:, t] < r
        if closer:
            c &= d[:, t] < d[:, 1 - t]
        if vmax is not None:
            c &= F["rel"][:, t] < vmax
        for a, b in F["periods"]:
            s, e = runs_bool(c[a:b])
            keep = (e - s) >= k
            conf[t][a + s[keep] + k - 1] = True
    ev = np.full(n, -1, np.int8)
    ev[conf[0]] = 0
    ev[conf[1]] = 1
    both = conf[0] & conf[1]
    ev[both] = (d[both, 1] < d[both, 0]).astype(np.int8)
    lab = np.full(n, -1, np.int8)
    for a, b in F["periods"]:
        idx = np.where(ev[a:b] >= 0, np.arange(b - a), -1)
        last = np.maximum.accumulate(idx)
        lab[a:b] = np.where(last >= 0, ev[a:b][np.clip(last, 0, None)], -1)
    return lab


def featlib_labels(F, mode, dist=None, frames=None):
    """featlib.timed_team_labels (base / mid), optionally with its CTRL_DIST / CTRL_FRAMES overridden."""
    dmin = F["dteam"].min(1)
    near = F["dteam"].argmin(1).astype(np.int8)
    old = (featlib.CTRL_DIST, featlib.CTRL_FRAMES)
    try:
        if dist is not None:
            featlib.CTRL_DIST, featlib.CTRL_FRAMES = dist, frames
        return featlib.timed_team_labels(dmin, near, F["vis"], F["periods"], mode)
    finally:
        featlib.CTRL_DIST, featlib.CTRL_FRAMES = old


def name_of(r, k, closer, vmax):
    return f"r{r:g}_k{k}_c{int(closer)}_v{'none' if vmax is None else f'{vmax:g}'}"


def teacher_by_name(F, name):
    if name in REFS:
        if name == "base_12f_1.5m":
            return featlib_labels(F, "base")
        if name == "mid_12f_1.5m":
            return featlib_labels(F, "mid")
        return featlib_labels(F, "mid", dist=1.0, frames=6)
    for r, k, c, v in product(GRID_R, GRID_K, GRID_C, GRID_V):
        if name_of(r, k, c, v) == name:
            return contact_teacher(F, r, k, c, v)
    raise KeyError(name)


# ----------------------------------------------------------------------------- metrics
def switches(codes, period):
    ok = (codes[1:] >= 0) & (codes[:-1] >= 0) & (codes[1:] != codes[:-1])
    ok &= (period[1:] == period[:-1]) & (period[1:] > 0)
    idx = np.flatnonzero(ok) + 1
    return idx, codes[idx]


def spans(codes, slices):
    """Team spells (start, end exclusive, team) inside the period slices; codes >= 2 break them."""
    out = [[], [], []]
    for a, b in slices:
        sub = codes[a:b]
        cut = np.flatnonzero(sub[1:] != sub[:-1]) + 1
        st, en = np.r_[0, cut], np.r_[cut, len(sub)]
        keep = sub[st] < 2
        out[0].append(st[keep] + a)
        out[1].append(en[keep] + a)
        out[2].append(sub[st][keep])
    return [np.concatenate(x).astype(np.int64) if x else np.zeros(0, np.int64) for x in out]


def recall_counts(ps, pe, pv, ts, te, tv):
    """Hits and totals per duration bin (<2 s, 2-5 s, >=5 s) of provider spells, IoU >= 0.5."""
    dur = (pe - ps) / FPS
    bins = np.digitize(dur, [2, 5])
    tot = np.bincount(bins, minlength=3)[:3].astype(np.int64)
    if len(ts) == 0 or len(ps) == 0:
        return np.zeros(3, np.int64), tot
    inter = np.clip(np.minimum(pe[:, None], te[None]) - np.maximum(ps[:, None], ts[None]), 0, None)
    union = (pe - ps)[:, None] + (te - ts)[None] - inter
    iou = np.where((pv[:, None] == tv[None]) & (inter > 0), inter / np.maximum(union, 1), 0.0)
    rec = iou.max(1) >= 0.5
    hits = np.bincount(bins[rec], minlength=3)[:3].astype(np.int64)
    return hits, tot


def evaluate(lab, ref, F):
    alive = ref < 2
    per = F["period"]
    prov = np.where(alive, ref, -1).astype(np.int8)
    pf, pn = switches(prov, per)
    tf, tn = switches(lab, per)
    delays, unm = [], 0
    for team in (0, 1):
        P = pf[pn == team]
        T = tf[tn == team]
        if len(P) == 0:
            continue
        if len(T) == 0:
            unm += len(P)
            continue
        i = np.searchsorted(T, P)
        left = T[np.clip(i - 1, 0, len(T) - 1)]
        right = T[np.clip(i, 0, len(T) - 1)]
        cand = np.where(np.abs(left - P) <= np.abs(right - P), left, right)
        dd = cand - P
        ok = np.abs(dd) <= SW_WIN
        delays.append(dd[ok])
        unm += int((~ok).sum())
    pred = np.where(ref == 2, 2, np.where(ref == 3, 3, np.where(lab >= 0, lab, 3))).astype(np.int8)
    runs = pm.valid_runs(ref)
    filled = pm.fill_abstentions(pred.copy(), runs)
    f1 = pm.spell_scores(ref, filled, runs)["mean_f1"]
    ps, pe, pv = spans(ref, F["periods"])
    ts, te, tv = spans(filled, F["periods"])
    hits, tot = recall_counts(ps, pe, pv, ts, te, tv)
    return dict(agree_n=int((lab[alive] == ref[alive]).sum()), alive_n=int(alive.sum()),
                cov_n=int((lab[alive] >= 0).sum()), f1=f1,
                delays=np.concatenate(delays) if delays else np.zeros(0, np.int64),
                unm=unm, n_prov=len(pf), n_tsw=len(tf), hits=hits, tot=tot)


def aggregate(results, keys):
    rs = [results[k] for k in keys]
    alive = sum(r["alive_n"] for r in rs)
    delays = np.concatenate([r["delays"] for r in rs])
    n_prov = sum(r["n_prov"] for r in rs)
    hits = sum(r["hits"] for r in rs)
    tot = sum(r["tot"] for r in rs)
    out = dict(agree=sum(r["agree_n"] for r in rs) / alive, coverage=sum(r["cov_n"] for r in rs) / alive,
               spellF1=float(np.mean([r["f1"] for r in rs])),
               delay_med=float(np.median(delays)) if len(delays) else np.nan,
               delay_q25=float(np.percentile(delays, 25)) if len(delays) else np.nan,
               delay_q75=float(np.percentile(delays, 75)) if len(delays) else np.nan,
               unmatched=sum(r["unm"] for r in rs) / max(n_prov, 1), n_prov=n_prov,
               teacher_sw_per_prov=sum(r["n_tsw"] for r in rs) / max(n_prov, 1))
    for j, lab in enumerate(("lt2", "2_5", "ge5")):
        out[f"rec_{lab}"] = hits[j] / tot[j] if tot[j] else np.nan
    return out


# ----------------------------------------------------------------------------- inputs
def dfl_inputs(gid):
    g = dfl_lib.load_game(gid)
    lab = dfl_lib.label_hapd(g)
    ref = np.select([lab == "H", lab == "A"], [0, 1], 2).astype(np.int8)
    return ref, features(g.xy, g.team, g.ball, g.period)


def metrica_inputs(gid):
    g = load_metrica(gid)
    ref = official_style_gts(g)[0]["cross"].astype(np.int8)
    return ref, features(g.xy, g.team, g.ball, g.period)


def main():
    os.makedirs(OUT, exist_ok=True)
    results = {}
    names = [name_of(r, k, c, v) for r, k, c, v in product(GRID_R, GRID_K, GRID_C, GRID_V)] + list(REFS)
    for gid in TUNE + TEST:
        ref, F = dfl_inputs(gid)
        base = featlib_labels(F, "base")
        for name in names:
            lab = teacher_by_name(F, name)
            res = evaluate(lab, ref, F)
            res["same_as_base"] = float(np.mean(lab == base))
            results[(name, gid)] = res
        log(f"DFL {gid}: {len(names)} teachers done, peak RSS {peak_mb():.0f} MB")
        del ref, F
    tune_names = [n for n in names if n not in REFS]
    best = max(tune_names, key=lambda n: aggregate(results, [(n, g) for g in TUNE])["spellF1"])
    log(f"best DFL-tune teacher: {best}")

    rows = []
    for name in names:
        row = dict(teacher=name, kind="ref" if name in REFS else "grid")
        for sub, gids in (("tune", TUNE), ("test", TEST)):
            for key, val in aggregate(results, [(name, g) for g in gids]).items():
                row[f"{sub}_{key}"] = val
        row["tune_same_as_base"] = np.mean([results[(name, g)]["same_as_base"] for g in TUNE])
        rows.append(row)
    sweep = pd.DataFrame(rows).sort_values("tune_spellF1", ascending=False)
    sweep.to_csv(os.path.join(OUT, "sweep.csv"), index=False)
    log(f"wrote {os.path.join(OUT, 'sweep.csv')}")

    cols = ["teacher", "tune_spellF1", "tune_agree", "tune_delay_med", "tune_unmatched", "tune_rec_lt2",
            "tune_rec_2_5", "tune_rec_ge5", "test_spellF1", "test_agree", "test_delay_med", "test_unmatched",
            "test_rec_lt2", "test_rec_2_5", "test_rec_ge5"]
    print(sweep[cols].head(5).round(3).to_string(index=False), flush=True)
    print(sweep[sweep.kind == "ref"][cols].round(3).to_string(index=False), flush=True)

    # Metrica transfer: best DFL-tune teacher and references
    transfer_names = [best] + list(REFS)
    for gid in METRICA:
        ref, F = metrica_inputs(gid)
        for name in transfer_names:
            results[(name, ("M", gid))] = evaluate(teacher_by_name(F, name), ref, F)
        log(f"Metrica {gid}: done, peak RSS {peak_mb():.0f} MB")
        del ref, F
    trows = []
    for name in transfer_names:
        keys = [(name, ("M", g)) for g in METRICA]
        for g in METRICA:
            trows.append(dict(teacher=name, game=g, **aggregate(results, [(name, ("M", g))])))
        trows.append(dict(teacher=name, game="mean", **aggregate(results, keys)))
    transfer = pd.DataFrame(trows)
    transfer.to_csv(os.path.join(OUT, "transfer.csv"), index=False)
    print(transfer[["teacher", "game", "agree", "coverage", "spellF1", "delay_med", "delay_q25", "delay_q75",
                    "unmatched", "rec_lt2", "rec_2_5", "rec_ge5"]].round(3).to_string(index=False), flush=True)
    log(f"wrote {os.path.join(OUT, 'transfer.csv')}; peak RSS {peak_mb():.0f} MB")


if __name__ == "__main__":
    main()
