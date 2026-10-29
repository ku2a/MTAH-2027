"""DFL raw events as a catalog, and event-derived possession / dead-ball proxies vs the provider labels.

Measures, over the 7 DFL matches (one at a time, from the dfl_lib cache):
  1. Catalog: type / subtype chains, events per minute, attributes per type and value counts of the
     important ones, the "Delete" events and the VideoAssistantAction events.
  2. Timing: gap between each event and the nearest tracked frame, events outside the halves, events
     per provider spell (H / A / D).
  3. BallPossessionPhase: distinct phases, phase changes vs provider label changes (lag), and the
     TacklingGame PossessionChange flag vs the provider label.
  4. Mapping DFL -> Metrica vocabulary (Metrica events read with metrica_lib, cache only).
  5. Event-derived possession proxy (Metrica possession_codes style: team of the last on-ball event,
     carried forward; D from the provider) vs the provider H/A on alive frames.
  6. Pure event dead-ball proxy (stop event -> restart event, metrica_lib.dead_intervals style) vs the
     provider BallStatus: frame agreement, dead precision / recall, boundary lags.

Run from the repo root (about 1-2 min; one match in memory at a time):
    uv run python scripts/explore/dfl_events.py
Writes out/explore/dfl_eda/dfl_events_per_match.csv and dfl_events_catalog.csv.
Only aggregates are printed (DFL rows are public, but the table stays short anyway).
"""
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dfl_lib import FPS, MATCHES, label_hapd, load_game, spells  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "explore" / "dfl_eda"
MAX_LAG = 15 * FPS  # frames: a provider change is matched to an event change within +-15 s

# On-ball events (a player touches the ball). Owner events are the ones that give possession.
ON_BALL = {"Play", "ShotAtGoal", "TacklingGame", "BallClaiming", "OtherBallAction", "Run", "Nutmeg",
           "BallDeflection", "SpectacularPlay", "PossessionLossBeforeGoal", "OtherPlayerAction",
           "ChanceWithoutShot"}
OWNER = {"Play", "ShotAtGoal", "BallClaiming", "OtherBallAction", "ThrowIn", "CornerKick", "GoalKick",
         "FreeKick", "KickOff", "Penalty"}
RESTART = {"ThrowIn", "CornerKick", "GoalKick", "FreeKick", "Penalty", "RefereeBall"}  # + KickOff not first
STOP = {"Foul", "Offside", "FinalWhistle"}  # + ShotAtGoal/SuccessfulShot (goal)
IMPORTANT = ("Evaluation", "Height", "Distance", "PossessionChange", "Type", "WinnerResult", "LoserRole",
             "WinnerRole", "ProofedEvent", "FinalDecision", "Reason", "TypeOfShot", "ChanceEvaluation",
             "FoulType", "PlayOrigin", "GoalKeeperInvolved")


# ----------------------------------------------------------------------------------- helpers

def attr_get(d, name):
    """Value of the attribute `name` (keys are 'Element.Attribute'), or None."""
    for k, v in d.items():
        if k == name or k.endswith("." + name):
            return v
    return None


def nearest_lag(src, ref, max_lag):
    """For each src frame: signed lag (ref - src) to the nearest ref frame, NaN if beyond max_lag."""
    if len(src) == 0 or len(ref) == 0:
        return np.full(len(src), np.nan)
    i = np.searchsorted(ref, src)
    cands = np.stack([ref[np.clip(i - 1, 0, len(ref) - 1)] - src, ref[np.clip(i, 0, len(ref) - 1)] - src])
    best = cands[np.argmin(np.abs(cands), axis=0), np.arange(len(src))].astype(float)
    return np.where(np.abs(best) <= max_lag, best, np.nan)


def alive_changes(team, alive):
    """Frames where the provider H/A label changes, counting only alive frames (dead gaps skipped)."""
    idx = np.flatnonzero(alive)
    lab = team[idx]
    return idx[np.flatnonzero(lab[1:] != lab[:-1]) + 1]


def pct(x, qs=(10, 50, 90)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return "n/a"
    return " / ".join(f"{np.percentile(x, q):.2f}" for q in qs)


def block_agree(ok, pt, prov_team, block=5 * 60 * FPS):
    """(start minute, agreement %) per 5-minute block of alive frames, to find stretches that disagree."""
    out = []
    for s in range(0, len(ok), block):
        m = ok[s:s + block]
        if m.sum() > 0:
            out.append((s / FPS / 60, 100 * float(np.mean(pt[s:s + block][m] == prov_team[s:s + block][m]))))
    return out


def runs(mask):
    """(start, end_exclusive) of the True runs of a boolean array."""
    m = np.r_[False, mask, False].astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


# ----------------------------------------------------------------------------------- per match

def owner_proxy(ev, N, variant):
    """Team of the last owner event carried forward. variant 'B' also counts tackles with PossessionChange."""
    m = ev["type"].isin(OWNER) & ev["team"].isin([0, 1])
    if variant == "C":  # Metrica's OWN set has no free "other ball action": drop it
        m = m & (ev["type"] != "OtherBallAction")
    if variant == "B":
        m = m | ((ev["type"] == "TacklingGame") & (ev["pch"] == "true") & ev["team"].isin([0, 1]))
    sel = ev[m]
    own = np.full(N, np.nan)
    own[sel["frame"].values] = sel["team"].values  # events are time-sorted: the last one in a frame wins
    return pd.Series(own).ffill().bfill().values


def dead_proxy(ev, N):
    """Metrica-style dead ball from events: [stop, restart) for each restart, with the stop the last
    stop / live event of the same period before it. Plus the outside-play windows."""
    typ, sub, per, fr = ev["type"].values, ev["subtype"].values, ev["period"].values, ev["frame"].values
    first_of_period = {}
    for i, p in enumerate(per):
        first_of_period.setdefault(p, i)
    kick_first = set(first_of_period.values())
    is_restart = np.array([t in RESTART or (t == "KickOff" and i not in kick_first)
                           for i, t in enumerate(typ)])
    is_stop = np.array([t in STOP or (t == "ShotAtGoal" and s == "SuccessfulShot") for t, s in zip(typ, sub)])
    is_live = np.array([t in ON_BALL for t in typ])
    eps = []
    for i in np.flatnonzero(is_restart):
        stop, why = None, None
        for j in range(i - 1, -1, -1):
            if per[j] != per[i] or is_restart[j]:
                break
            if is_stop[j] or is_live[j]:
                stop, why = fr[j], f"{typ[j]}|{sub[j]}"
                break
        if stop is not None and stop < fr[i]:
            eps.append((int(stop), int(fr[i]), why, f"{typ[i]}|{sub[i]}"))
    dead = np.zeros(N, bool)
    for a, b, _, _ in eps:
        dead[a:b] = True
    # outside play: before the first event, between the last event of half 1 and the first of half 2,
    # after the last event of half 2
    p1, p2 = ev[ev["period"] == 1], ev[ev["period"] == 2]
    if len(p1) and len(p2):
        win = [(0, p1["frame"].min()), (p1["frame"].max(), p2["frame"].min()), (p2["frame"].max(), N)]
        for a, b in win:
            dead[int(a):int(b)] = True
    else:
        win = []
    return dead, eps, win


def analyze(gid):
    g = load_game(gid)
    N = len(g.period)
    minutes = N / FPS / 60
    ev = g.events.sort_values(["t_ms", "event_id"], kind="stable").reset_index(drop=True)
    A = [json.loads(s) for s in ev["attrs"]]
    ev["bpp"] = [attr_get(d, "BallPossessionPhase") for d in A]
    ev["bpp"] = pd.to_numeric(ev["bpp"], errors="coerce")
    ev["pch"] = [attr_get(d, "PossessionChange") for d in A]
    ev["eid"] = ev["event_id"].astype(np.int64)
    lab = label_hapd(g)
    st, poss = g.status, g.poss
    alive = (st == 1) & np.isin(poss, [1, 2])
    prov_team = np.where(poss == 1, 0, 1).astype(np.int8)
    valid_st = st >= 0
    res = dict(gid=gid, minutes=minutes, n_events=len(ev), events_per_min=len(ev) / minutes,
               alive_share=float((st == 1).mean()), dead_share=float((st == 0).mean()),
               missing_status_share=float((st < 0).mean()))
    # ---- catalog
    res["counts"] = collections.Counter(zip(ev["type"], ev["subtype"]))
    res["team_missing"] = collections.Counter(ev.loc[ev["team"] < 0, "type"])
    res["attr_keys"] = collections.Counter((t, k) for t, d in zip(ev["type"], A) for k in d)
    res["attr_vals"] = collections.Counter(
        (t, k, str(v)) for t, d in zip(ev["type"], A) for k, v in d.items() if k.split(".")[-1] in IMPORTANT)
    # ---- Delete and ids
    ids = ev["eid"].values
    dele = ev["type"].values == "Delete"
    idset = set(ids.tolist())
    res["id_missing"] = int((ids.max() - ids.min() + 1) - len(idset))
    res["n_delete"] = int(dele.sum())
    res["delete_prev_id_present"] = float(np.mean([(i - 1) in idset for i in ids[dele]])) if dele.any() else np.nan
    res["event_prev_id_present"] = float(np.mean([(i - 1) in idset for i in ids[~dele]]))
    srt = ev.sort_values("eid")
    prev_type, prev_dt = [], []
    for k in np.flatnonzero(srt["type"].values == "Delete"):
        if k == 0:
            continue
        prev_type.append(srt["type"].values[k - 1])
        prev_dt.append((srt["t_ms"].values[k] - srt["t_ms"].values[k - 1]) / 1000)
    res["delete_prev_type"] = collections.Counter(prev_type)
    res["delete_prev_dt_s"] = np.array(prev_dt)
    t_ms = ev["t_ms"].values
    near = [int(np.sum((np.abs(t_ms - t) <= 1000) & ~dele) - 0) for t in t_ms[dele]]
    res["delete_nonDelete_within_1s"] = np.array(near)
    res["vas"] = ev.loc[ev["type"] == "VideoAssistantAction", "attrs"].tolist()
    # ---- timing
    gap = ev["gap_ms"].values.astype(float)
    res["gap_ms"] = gap
    tr_t = g.t_ms
    first = {p: tr_t[g.period == p].min() for p in (1, 2)}
    last = {p: tr_t[g.period == p].max() for p in (1, 2)}
    res["out_before"] = int((t_ms < first[1]).sum())
    res["out_break"] = int(((t_ms > last[1]) & (t_ms < first[2])).sum())
    res["out_after"] = int((t_ms > last[2]).sum())
    # ---- events per provider spell
    fr = ev["frame"].values
    on = ev["type"].isin(ON_BALL).values
    sp_ev, sp_on, sp_lab = [], [], []
    for s0, s1, lb in spells(lab):
        sp_ev.append(np.searchsorted(fr, s1) - np.searchsorted(fr, s0))
        sp_on.append(np.sum(on[np.searchsorted(fr, s0):np.searchsorted(fr, s1)]))
        sp_lab.append(lb)
    sp_ev, sp_on, sp_lab = np.array(sp_ev), np.array(sp_on), np.array(sp_lab)
    ha = sp_lab != "D"
    res["spells_total"] = len(sp_lab)
    res["spells_per_min"] = len(sp_lab) / minutes
    res["ha_spell_events_median"] = float(np.median(sp_ev[ha]))
    res["ha_spell_zero_ontball_pct"] = float(100 * np.mean(sp_on[ha] == 0))
    res["d_spell_events_median"] = float(np.median(sp_ev[~ha])) if (~ha).any() else np.nan
    res["ha_spell_len_s_median"] = float(np.median(
        [(b - a) / FPS for a, b, lb in spells(lab) if lb != "D"]))
    # ---- BallPossessionPhase
    bm = ev["bpp"].notna().values
    se = ev[bm]
    bp = se["bpp"].values.astype(int)
    d = np.diff(bp)
    res["bpp_types"] = collections.Counter(se["type"])
    res["bpp_distinct"] = int(len(set(bp.tolist())))
    res["bpp_min_max"] = (int(bp.min()), int(bp.max()))
    res["bpp_d1_pct"] = float(100 * np.mean(d == 1))
    res["bpp_d0_pct"] = float(100 * np.mean(d == 0))
    res["bpp_dneg_pct"] = float(100 * np.mean(d < 0))
    res["bpp_djump_pct"] = float(100 * np.mean(d > 1))
    chg = np.flatnonzero(d != 0) + 1
    res["bpp_changes"] = len(chg)
    ch_fr = se["frame"].values[chg]
    tm = se["team"].values
    tch = np.flatnonzero((tm[1:] != tm[:-1]) & (tm[1:] >= 0) & (tm[:-1] >= 0)) + 1
    tch_fr = se["frame"].values[tch]
    prov_ch = alive_changes(prov_team, alive)
    res["prov_changes"] = len(prov_ch)
    res["ha_spells_alive"] = len(prov_ch) + 1
    res["bpp_lag_s"] = nearest_lag(ch_fr, prov_ch, MAX_LAG) / FPS
    res["teamchg_lag_s"] = nearest_lag(tch_fr, prov_ch, MAX_LAG) / FPS
    res["teamchg_n"] = len(tch)
    res["bpp_change_team_eq_prov"] = float(np.mean(
        (tm[chg] == prov_team[ch_fr])[alive[ch_fr]])) if alive[ch_fr].any() else np.nan
    # TacklingGame PossessionChange flag: winner vs provider label 1 s after and 2 s before
    tk = ev[(ev["type"] == "TacklingGame") & (ev["pch"] == "true")]
    f = tk["frame"].values
    after = np.clip(f + FPS, 0, N - 1)
    before = np.clip(f - 2 * FPS, 0, N - 1)
    okA = alive[after] & (tk["team"].values >= 0)
    res["tackle_pch_n"] = len(tk)
    res["tackle_winner_eq_after"] = float(np.mean((prov_team[after] == tk["team"].values)[okA])) if okA.any() else np.nan
    res["tackle_changed"] = float(np.mean((prov_team[after] != prov_team[before])[okA & alive[before]])) \
        if (okA & alive[before]).any() else np.nan
    # ---- proxy possession, variants A (owner events) and B (+ tackles with PossessionChange)
    res["proxy"] = {}
    for variant in ("A", "B", "C"):
        own = owner_proxy(ev, N, variant)
        pt = own.copy()
        ok = alive & np.isfinite(pt)
        agree = (pt[ok] == prov_team[ok]).astype(float)
        labp = np.where(st != 1, "D", np.where(pt == 0, "H", "A"))
        ps = spells(labp)
        mism = ok & (pt != prov_team)
        mrun = runs(mism)
        run_len = np.array([(b - a) / FPS for a, b in mrun])
        # provider change points vs proxy change points (alive only)
        provc = prov_ch
        proxc = alive_changes(np.nan_to_num(pt, nan=-1).astype(int), alive)
        lag = nearest_lag(provc, proxc, MAX_LAG) / FPS
        # type of the last on-ball event before each mismatch run
        last_types = collections.Counter()
        ev_fr = ev["frame"].values
        for a, b in mrun:
            k = np.searchsorted(ev_fr, a, side="right") - 1
            if k >= 0:
                last_types[f"{ev['type'].values[k]}|{ev['subtype'].values[k]}"] += 1
        res["proxy"][variant] = dict(
            agree=float(100 * agree.mean()), agree_n=int(ok.sum()), unk=int((alive & ~np.isfinite(pt)).sum()),
            spells_per_min=len(ps) / minutes, dead_share=float(100 * (st == 0).mean()),
            changes_per_min=len(proxc) / minutes, prov_changes_per_min=len(provc) / minutes,
            runs=len(mrun), run_len_s=run_len, run_types=last_types,
            mism_share=float(100 * mism.sum() / max(ok.sum(), 1)), lag_s=lag,
            block_agree=block_agree(ok, pt, prov_team))
    # ---- pure event dead-ball proxy
    dead, eps, win = dead_proxy(ev, N)
    valid = valid_st
    pdead = dead
    pdv = pdead[valid]
    tdv = (st == 0)[valid]
    tp = float(np.sum(pdv & tdv))
    win_mask = np.zeros(N, bool)
    if win:
        win_mask[int(ev["frame"].min()):int(ev["frame"].max()) + 1] = True
    wv = valid & win_mask
    res["dead"] = dict(
        n_eps=len(eps), eps_stop=collections.Counter(e[2] for e in eps),
        eps_restart=collections.Counter(e[3] for e in eps),
        prov_dead_share=float(100 * (st == 0).mean()), proxy_dead_share=float(100 * pdead.mean()),
        agree=float(100 * np.mean((pdead == (st == 0))[valid])),
        agree_win=float(100 * np.mean((pdead == (st == 0))[wv])),
        precision=tp / max(pdv.sum(), 1), recall=tp / max(tdv.sum(), 1),
        precision_win=float(np.sum((pdead & (st == 0))[wv]) / max(np.sum(pdead[wv]), 1)),
        recall_win=float(np.sum((pdead & (st == 0))[wv]) / max(np.sum((st == 0)[wv]), 1)),
        prov_eps=len(runs(st == 0)), prov_eps_len_s=np.array([(b - a) / FPS for a, b in runs(st == 0)]),
        on_lag_s=nearest_lag(np.flatnonzero((st[1:] == 0) & (st[:-1] == 1)) + 1,
                             np.flatnonzero(pdead[1:] & ~pdead[:-1]) + 1, MAX_LAG) / FPS,
        off_lag_s=nearest_lag(np.flatnonzero((st[1:] == 1) & (st[:-1] == 0)) + 1,
                              np.flatnonzero(~pdead[1:] & pdead[:-1]) + 1, MAX_LAG) / FPS,
        n_prov_on=int(np.sum((st[1:] == 0) & (st[:-1] == 1))),
        n_prox_on=int(np.sum(pdead[1:] & ~pdead[:-1])),
        pairs=collections.Counter(f"{e[2]} -> {e[3]}" for e in eps))
    # ---- per-match tables kept for the Metrica comparison
    res["lab_spells_total"] = len(spells(lab))
    return res


# ----------------------------------------------------------------------------------- Metrica mapping

def dfl_to_metrica(t, s):
    """Metrica-equivalent of a DFL event (approximate; the note lists what does not map)."""
    s0 = s.split("/")[-1] if s else ""
    if t == "Play":
        return {"Pass": "PASS", "Cross": "PASS (CROSS)"}.get(s0, "PASS?")
    if t == "ShotAtGoal":
        return {"ShotWide": "SHOT | OFF TARGET", "SavedShot": "SHOT | ON TARGET-SAVED",
                "BlockedShot": "SHOT | BLOCKED", "SuccessfulShot": "SHOT | ON TARGET-GOAL",
                "ShotWoodWork": "SHOT | WOODWORK", "OtherShot": "SHOT | (other)"}.get(s0, "SHOT?")
    if t == "TacklingGame":
        return "CHALLENGE (WON/LOST by WinnerResult)"
    if t == "BallClaiming":
        return "RECOVERY | INTERCEPTION (if Type=InterceptedBall)"
    if t == "OtherBallAction":
        return "none (BALL LOST/RECOVERY/PASS? by context)"
    if t == "ThrowIn":
        return "SET PIECE | THROW IN (+ BALL OUT implicit)"
    if t == "CornerKick":
        return "SET PIECE | CORNER KICK (+ BALL OUT implicit)"
    if t == "GoalKick":
        return "PASS | GOAL KICK"
    if t == "FreeKick":
        return "SET PIECE | FREE KICK"
    if t == "KickOff":
        return "SET PIECE | KICK OFF"
    if t == "Penalty":
        return "SET PIECE | PENALTY"
    if t == "Foul":
        return "FAULT RECEIVED (for TeamFouled)"
    if t == "Offside":
        return "BALL LOST | OFFSIDE"
    if t in ("Caution", "CautionTeamofficial", "PlayerNotSentOff"):
        return "CARD | YELLOW (Metrica only has YELLOW)"
    if t == "Run":
        return "CARRY (approx.)"
    if t == "FinalWhistle":
        return "BALL LOST | END HALF (approx.)"
    if t == "RefereeBall":
        return "SET PIECE? (dropped ball, no Metrica type)"
    if t == "Nutmeg":
        return "CHALLENGE | DRIBBLE-WON (approx.)"
    if t == "BallDeflection":
        return "none (no possession change)"
    return "none"


# ----------------------------------------------------------------------------------- Metrica catalog

def metrica_catalog():
    import metrica_lib
    rows = []
    print("\n== Metrica events (metrica_lib cache), top-level type | subtype, counts per game 1 / 2 / 3")
    counts = {}
    for gid in (1, 2, 3):
        m = metrica_lib.load_game(gid)
        counts[gid] = collections.Counter(zip(m.events["type"], m.events["subtype"]))
        rows.append((gid, len(m.events), int((m.period > 0).sum()) / FPS / 60))
    tot = collections.Counter()
    for c in counts.values():
        tot.update(c)
    for (t, s), n in tot.most_common(28):
        print(f"  {n:5d}  {t:<14} {s[:30]:<30} {counts[1][(t, s)]:4d} {counts[2][(t, s)]:4d} {counts[3][(t, s)]:4d}")
    for gid, n, mins in rows:
        print(f"  game {gid}: {n} events, {mins:.1f} min in play window, {n / mins:.1f} events/min")
    return tot


# ----------------------------------------------------------------------------------- report

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for gid in MATCHES:
        r = analyze(gid)
        results.append(r)
        print(f"done {gid}: events={r['n_events']} min={r['minutes']:.1f}", flush=True)
        import gc
        gc.collect()

    # ---- match table
    rowsp = []
    for r in results:
        pa, pb, d = r["proxy"]["A"], r["proxy"]["B"], r["dead"]
        rowsp.append(dict(
            match=r["gid"], minutes=round(r["minutes"], 1), events=r["n_events"],
            events_per_min=round(r["events_per_min"], 1), prov_dead_pct=round(100 * r["dead_share"], 1),
            prov_spells_per_min=round(r["spells_per_min"], 2), ha_spell_events_median=r["ha_spell_events_median"],
            ha_spell_zero_ontball_pct=round(r["ha_spell_zero_ontball_pct"], 1),
            bpp_distinct=r["bpp_distinct"], bpp_changes=r["bpp_changes"], prov_ha_changes=r["prov_changes"],
            bpp_lag_s_p50=round(float(np.nanmedian(r["bpp_lag_s"])), 2),
            bpp_lag_within_1s_pct=round(100 * float(np.nanmean(np.abs(r["bpp_lag_s"]) <= 1)), 1),
            proxyA_agree_pct=round(pa["agree"], 2), proxyA_spells_per_min=round(pa["spells_per_min"], 2),
            proxyA_mism_runs=pa["runs"], proxyB_agree_pct=round(pb["agree"], 2),
            proxyB_spells_per_min=round(pb["spells_per_min"], 2),
            dead_proxy_eps=d["n_eps"], dead_proxy_pct=round(d["proxy_dead_share"], 1),
            dead_agree_pct=round(d["agree"], 2), dead_prec=round(d["precision"], 3), dead_rec=round(d["recall"], 3),
            dead_on_lag_s_p50=round(float(np.nanmedian(d["on_lag_s"])), 2),
            dead_off_lag_s_p50=round(float(np.nanmedian(d["off_lag_s"])), 2)))
    tab = pd.DataFrame(rowsp)
    tab.to_csv(OUT / "dfl_events_per_match.csv", index=False)
    print("\n== Per match (pct = %, lags in s, p50 = median)")
    with pd.option_context("display.width", 250, "display.max_columns", 60):
        print(tab.T.to_string())
    print("\n== Min-max over the 7 matches")
    for c in tab.columns[1:]:
        print(f"  {c:<28} {tab[c].min():>10} .. {tab[c].max():<10}")

    # ---- catalog
    tot = collections.Counter()
    for r in results:
        tot.update(r["counts"])
    print("\n== Catalog: type | subtype chain, pooled count, per match min..max, per min (pooled)")
    minutes_all = sum(r["minutes"] for r in results)
    cat_rows = []
    for (t, s), n in tot.most_common():
        per = [r["counts"].get((t, s), 0) for r in results]
        cat_rows.append(dict(type=t, subtype=s, total=n, per_match_min=min(per), per_match_max=max(per),
                             per_min=round(n / minutes_all, 3), metrica=dfl_to_metrica(t, s)))
    cat = pd.DataFrame(cat_rows)
    cat.to_csv(OUT / "dfl_events_catalog.csv", index=False)
    for _, c in cat.head(40).iterrows():
        print(f"  {c.total:6d} ({c.per_match_min}..{c.per_match_max})  {c.type:<20} {c.subtype[:34]:<34} "
              f"-> {c.metrica}")
    print(f"  distinct type|subtype: {len(tot)}; total events: {sum(tot.values())}; "
          f"events per match-minute (pooled): {sum(tot.values()) / minutes_all:.2f}")
    print("  events without team (per type, pooled):", dict(sum((r["team_missing"] for r in results),
                                                              collections.Counter())))

    # ---- attributes
    keys = sum((r["attr_keys"] for r in results), collections.Counter())
    print("\n== Attribute keys per type (pooled): key presence as % of the type's events")
    n_by_type = collections.Counter()
    for (t, s), n in tot.items():
        n_by_type[t] += n
    for t in sorted(n_by_type, key=lambda x: -n_by_type[x])[:20]:
        ks = [(k.split(".", 1)[1] + "@" + k.split(".", 1)[0], c) for (tt, k), c in keys.items() if tt == t]
        ks = sorted(ks, key=lambda x: -x[1])
        line = ", ".join(f"{k} {100 * c / n_by_type[t]:.0f}%" for k, c in ks[:14])
        print(f"  {t} (n={n_by_type[t]}): {line}")
    vals = sum((r["attr_vals"] for r in results), collections.Counter())
    print("\n== Value counts (pooled) of the important attributes")
    byk = collections.defaultdict(list)
    for (t, k, v), c in vals.items():
        byk[(t, k)].append((c, v))
    for (t, k) in sorted(byk):
        lst = sorted(byk[(t, k)], reverse=True)[:6]
        print(f"  {t}.{k.split('.')[-1]}: " + ", ".join(f"{v}={c}" for c, v in lst))

    # ---- Delete / VAR
    print("\n== Delete and ids")
    for r in results:
        print(f"  {r['gid']}: Delete={r['n_delete']} "
              f"prev_id_present(Delete)={r['delete_prev_id_present']:.2f} "
              f"prev_id_present(other)={r['event_prev_id_present']:.2f}")
    dprev = sum((r["delete_prev_type"] for r in results), collections.Counter())
    print("  type of the event with the previous EventId (pooled, top 8):", dprev.most_common(8))
    dd = np.concatenate([r["delete_prev_dt_s"] for r in results])
    print(f"  seconds from previous-id event to Delete (p10/p50/p90): {pct(dd)}; |dt|<=1 s: "
          f"{100 * np.mean(np.abs(dd) <= 1):.1f}%")
    nn = np.concatenate([r["delete_nonDelete_within_1s"] for r in results])
    print(f"  non-Delete events within +-1 s of a Delete: median {np.median(nn):.0f}, "
          f"share with none {100 * np.mean(nn == 0):.1f}%")
    vas = [v for r in results for v in r["vas"]]
    print(f"  VideoAssistantAction: {len(vas)} events; decisions are in the attrs (see value counts above)")

    # ---- timing
    gap = np.concatenate([r["gap_ms"] for r in results])
    print("\n== Timing")
    print(f"  gap event -> nearest frame (ms) p50/p90/p99/max: {np.percentile(gap, 50):.0f} / "
          f"{np.percentile(gap, 90):.0f} / {np.percentile(gap, 99):.0f} / {gap.max():.0f}; "
          f"<=20 ms: {100 * np.mean(gap <= 20):.1f}%; >1 s: {100 * np.mean(gap > 1000):.2f}%")
    print("  outside the play windows (per match before / break / after): "
          + ", ".join(f"{r['gid']}:{r['out_before']}/{r['out_break']}/{r['out_after']}" for r in results))
    print("  events per H/A spell, median (min..max over matches): "
          f"{min(r['ha_spell_events_median'] for r in results):.1f}..{max(r['ha_spell_events_median'] for r in results):.1f}; "
          f"H/A spells with zero on-ball events: {min(r['ha_spell_zero_ontball_pct'] for r in results):.1f}%.."
          f"{max(r['ha_spell_zero_ontball_pct'] for r in results):.1f}%")
    print(f"  median H/A spell length in s (per match): "
          f"{', '.join(f'{r['ha_spell_len_s_median']:.1f}' for r in results)}")

    # ---- BallPossessionPhase
    print("\n== BallPossessionPhase (phase changes vs provider H/A label changes, alive frames)")
    for r in results:
        print(f"  {r['gid']}: distinct={r['bpp_distinct']} min/max={r['bpp_min_max']} "
              f"d=+1 {r['bpp_d1_pct']:.1f}% d=0 {r['bpp_d0_pct']:.1f}% d<0 {r['bpp_dneg_pct']:.1f}% "
              f"d>1 {r['bpp_djump_pct']:.1f}% | phase changes {r['bpp_changes']} | "
              f"team changes {r['teamchg_n']} | provider H/A changes {r['prov_changes']} "
              f"(spells {r['ha_spells_alive']}) | phase-change lag s p10/p50/p90 "
              f"{pct(r['bpp_lag_s'])} | team-change lag s {pct(r['teamchg_lag_s'])} | "
              f"team==provider at change {100 * r['bpp_change_team_eq_prov']:.1f}%")
    print("  types carrying BallPossessionPhase (pooled):",
          dict(sum((r["bpp_types"] for r in results), collections.Counter()).most_common(10)))
    print("  TacklingGame PossessionChange=true (pooled n, winner == provider 1 s after, label changed):")
    for r in results:
        print(f"    {r['gid']}: n={r['tackle_pch_n']} winner_eq_after={100 * r['tackle_winner_eq_after']:.1f}% "
              f"changed={100 * r['tackle_changed']:.1f}%")

    # ---- proxy possession
    print("\n== Event-derived possession proxy vs provider (alive frames)")
    variants = (("A", "owner events incl. OtherBallAction"), ("B", "A + tackles with PossessionChange"),
                ("C", "A without OtherBallAction (Metrica-OWN-like)"))
    for variant, name in variants:
        print(f"  variant {variant} ({name}):")
        for r in results:
            p = r["proxy"][variant]
            worst = min(p["block_agree"], key=lambda x: x[1])
            print(f"    {r['gid']}: agree {p['agree']:.2f}% (n={p['agree_n']}) | spells/min proxy "
                  f"{p['spells_per_min']:.2f} vs provider {r['spells_per_min']:.2f} | "
                  f"mismatch runs {p['runs']} len s p10/p50/p90 {pct(p['run_len_s'])} | "
                  f"boundary lag s (proxy - provider) {pct(p['lag_s'])} | 5-min blocks <60%: "
                  f"{sum(a < 60 for _, a in p['block_agree'])}/{len(p['block_agree'])}, worst block at "
                  f"min {worst[0]:.0f} = {worst[1]:.1f}%")
        allt = sum((r["proxy"][variant]["run_types"] for r in results), collections.Counter())
        print("    last event before a mismatch run (pooled, top 10):", allt.most_common(10))

    # ---- dead proxy
    print("\n== Pure event dead-ball proxy vs provider BallStatus")
    for r in results:
        d = r["dead"]
        print(f"  {r['gid']}: eps={d['n_eps']} prov_dead {d['prov_dead_share']:.1f}% proxy_dead "
              f"{d['proxy_dead_share']:.1f}% | agree {d['agree']:.2f}% (play window {d['agree_win']:.2f}%) | "
              f"precision {d['precision']:.3f} recall {d['recall']:.3f} (window {d['precision_win']:.3f}/"
              f"{d['recall_win']:.3f}) | onsets prov/proxy {d['n_prov_on']}/{d['n_prox_on']} lag s "
              f"{pct(d['on_lag_s'])} | offset lag s {pct(d['off_lag_s'])} | provider dead eps "
              f"{d['prov_eps']} len s p10/p50/p90 {pct(d['prov_eps_len_s'])}")
    stp = sum((r["dead"]["eps_stop"] for r in results), collections.Counter())
    rst = sum((r["dead"]["eps_restart"] for r in results), collections.Counter())
    prs = sum((r["dead"]["pairs"] for r in results), collections.Counter())
    print("  stop types (pooled):", stp.most_common(8))
    print("  restart types (pooled):", rst.most_common(8))
    print("  stop -> restart pairs (pooled, top 10):", prs.most_common(10))

    # ---- Metrica side
    mt = metrica_catalog()
    print("\n== DFL -> Metrica mapping (pooled counts of the DFL type | subtype)")
    for (t, s), n in tot.most_common(40):
        print(f"  {n:6d}  {t:<20} {s[:30]:<30} -> {dfl_to_metrica(t, s)}")
    print("  Metrica types with no DFL counterpart: BALL OUT (DFL: only implied by ThrowIn/CornerKick/"
          "GoalKick restarts), CARRY (games 3 only)")


if __name__ == "__main__":
    main()
