"""exp-065: is the RV2 guard loss of R_both (exp-063) only a rhythm (possessions/min) effect?

RV2 (rv02_self_consistency, exp-055 protocol, realistic masks, 50% of visible play hidden, 5 seeds) is
rerun for:
  v4   (temp 0.85)                       native + rhythm-matched controls at 2.34 and 2.63
  v6   (temp 0.6, = exp063 v6)           native + rhythm-matched at 2.4, 2.63, 2.9
  R_both (exp063, temp 0.6)              native + rhythm-matched at 2.11, 2.4 (2.63 is native)
  v5   (cached build, temp 0.4 and 0.85) native only; its rhythm control is v4 at the same rhythm

The rhythm is the exp063 definition (nw_metrics: possessions/min, public window excluded). The only
lever is the decoder temperature (secant search on log temp, tolerance 0.015 poss/min).
Every guard cell uses its OWN real-ball decode as the reference (ref_self), as in exp048.
The 5 masks are the ones exp063 uses (built from the v4 cache), so native numbers must match
out/explore/exp063/guard_table.csv (checked at the end). Block 0 (public window) is dropped: 19 blocks.

Outputs (out/explore/exp065/): cells.json (cache), guard_rhythm.csv, bootstrap.csv, run.txt.
Only aggregates are printed.

    OMP_NUM_THREADS=2 uv run python scripts/explore/exp065_guard_rhythm.py
"""
import json
import math
import os
import resource
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import exp063_barath_real_labels as e63  # noqa: E402  (import has no side effects: main() is guarded)
import featlib  # noqa: E402
import rvlib  # noqa: E402
import rv02_self_consistency as rv2  # noqa: E402

OUT = os.path.join(ROOT, "out", "explore", "exp065")
CELLS = os.path.join(OUT, "cells.json")
EXP063 = os.path.join(ROOT, "out", "explore", "exp063", "guard_table.csv")
FPS = 25
T0 = time.time()
TOL = 0.015
TARGETS = {"v4": [2.34, 2.63], "v6": [2.4, 2.63, 2.9], "R_both": [2.11, 2.4]}
NATIVE_T = {"v4": 0.85, "v6": e63.V6_TEMP, "R_both": e63.V6_TEMP, "v5": 0.4, "v5_t085": 0.85}


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def mem_available_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    return float("nan")


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def ov_of(v):
    """Tuple (p_vis, p_free, p_dead, prior, temp) from e63.variant_inputs -> decode overrides."""
    return dict(p_vis=v[0], p_free=v[1], p_dead=v[2], prior=v[3], temp=v[4])


def main():
    os.makedirs(OUT, exist_ok=True)
    waited = 0
    while mem_available_gb() < 2.0 and waited < 1800:
        log(f"available {mem_available_gb():.1f} GB < 2 GB; waiting 2 min")
        time.sleep(120)
        waited += 120
    if mem_available_gb() < 2.0:
        raise SystemExit("less than 2 GB available for 30 min; stop")

    m4 = rvlib.load_build("v4")
    m5 = rvlib.load_build("v5")
    assert np.array_equal(m4["bv"], m5["bv"]) and np.array_equal(m4["play"], m5["play"]), "v4/v5 masks differ"
    assert [tuple(p) for p in m4["periods"]] == [tuple(p) for p in m5["periods"]]
    play, periods = m4["play"], m4["periods"]
    win = e63.window_mask(len(play))
    zc = np.load(os.path.join(e63.EXP055, "bar_clean_probs.npz"))
    zd = np.load(os.path.join(e63.EXP055, "pdead_bar.npz"))
    B = np.load(os.path.join(e63.OUT, "bar_probs.npz"))
    V, _ = e63.variant_inputs(m4, zc, zd, B)
    BASE = {
        "v4": (m4, dict(p_vis=m4["p_vis"], p_free=m4["p_free"], p_dead=zd["v4"], prior=float(m4["prior"]),
                        temp=NATIVE_T["v4"])),
        "v6": (m4, dict(ov_of(V["v6"]), temp=NATIVE_T["v6"])),
        "R_both": (m4, dict(ov_of(V["R_both"]), temp=NATIVE_T["R_both"])),
        "v5": (m5, {"temp": NATIVE_T["v5"]}),
        "v5_t085": (m5, {"temp": NATIVE_T["v5_t085"]}),
    }
    FAMILY = {"v4": "v4", "v6": "v6", "R_both": "v6", "v5": "v4", "v5_t085": "v4"}

    def dec(variant, temp, vis=None):
        base, ov = BASE[variant]
        return rvlib.decode(base, base["bv"] if vis is None else vis, **dict(ov, temp=float(temp)))

    def poss(pred):
        return e63.nw_metrics(pred, pred, play, win, periods)["poss_pm"]

    # masks: exactly the exp063 construction (v4 cache, realistic, 50% hidden, seeds 0-4)
    tr = featlib.load_tracking()
    hz = rv2.gap_hazard(m4, tr)
    del tr
    lengths = np.array([b - a for a, b in rv2.episodes(~m4["bv"] & play) if b - a >= FPS])
    rv2.HIDE_FRAC = 0.5
    masks = [rv2.make_mask(m4, hz, lengths, np.random.default_rng(s)) for s in rv2.SEEDS]
    starts = rv2.block_starts(rv2.GRADED)
    assert starts[0] == featlib.LO and starts[0] + rv2.BLOCK == featlib.HI, "block 0 must be the public window"
    graded = rv2.graded_mask(len(play)) & play
    log(f"masks ready; peak RSS {peak_rss_mb():.0f} MB")

    cache = json.load(open(CELLS)) if os.path.exists(CELLS) else {}

    def cell(variant, temp, role):
        key = f"{variant}@{float(temp):.6f}"
        if key not in cache:
            pred = dec(variant, temp)
            acc = np.zeros(len(starts))
            for vm in masks:
                acc += rv2.block_scores(pred, dec(variant, temp, vm), starts, graded) / len(masks)
            cache[key] = dict(variant=variant, temp=float(temp), role=role, poss_pm=float(poss(pred)),
                              blocks=[float(x) for x in acc[1:]])  # block 0 = public window, dropped
            json.dump(cache, open(CELLS, "w"))
            log(f"{key}: poss/min {cache[key]['poss_pm']:.3f}, guard median "
                f"{np.median(cache[key]['blocks']):.4f}")
        return cache[key]

    def solve_temp(variant, target):
        """Secant on log(temp) until poss/min is within TOL of target; returns the temperature."""
        ts = [NATIVE_T[variant], NATIVE_T[variant] * 1.3]
        ps = [poss(dec(variant, t)) for t in ts]
        for _ in range(10):
            best = min(range(len(ts)), key=lambda i: abs(ps[i] - target))
            if abs(ps[best] - target) <= TOL:
                return ts[best]
            x0, x1 = math.log(ts[-2]), math.log(ts[-1])
            slope = (ps[-1] - ps[-2]) / (x1 - x0) if x1 != x0 else 0.0
            if slope <= 0.05:  # flat or wrong sign: step towards the target
                xn = x1 + (0.3 if target > ps[-1] else -0.3)
            else:
                xn = x1 + (target - ps[-1]) / slope
            xn = min(max(xn, math.log(0.05)), math.log(20.0))
            ts.append(math.exp(xn))
            ps.append(poss(dec(variant, ts[-1])))
        best = min(range(len(ts)), key=lambda i: abs(ps[i] - target))
        log(f"  {variant}: target {target} not within {TOL}; closest {ps[best]:.3f} at temp {ts[best]:.4f}")
        return ts[best]

    # native cells
    for v in NATIVE_T:
        cell(v, NATIVE_T[v], "native")
    # rhythm-matched cells
    for v, tg in TARGETS.items():
        for t_ in tg:
            temp = solve_temp(v, t_)
            cell(v, temp, f"matched_{t_}")

    # sanity: native cells equal exp063 guard_table (same masks, same decoder)
    ref063 = pd.read_csv(EXP063).set_index("variant")
    for name, key in (("v4", "v4@" + f"{NATIVE_T['v4']:.6f}"), ("v6", "v6@" + f"{NATIVE_T['v6']:.6f}"),
                      ("R_both", "R_both@" + f"{NATIVE_T['R_both']:.6f}")):
        ex = ref063.loc["v4_baseline" if name == "v4" else name, "guard_med"]
        log(f"check {name}: guard median {np.median(cache[key]['blocks']):.6f} vs exp063 {ex:.6f}")

    # rows for guard_rhythm.csv
    v4n = np.array(cache[f"v4@{NATIVE_T['v4']:.6f}"]["blocks"])
    fam_native = {"v4": v4n, "v6": np.array(cache[f"v6@{NATIVE_T['v6']:.6f}"]["blocks"])}
    rows = []
    for key, c in cache.items():
        b = np.array(c["blocks"])
        fam = FAMILY[c["variant"]]
        rows.append(dict(variant=c["variant"], temp=round(c["temp"], 4), role=c["role"], poss_pm=round(c["poss_pm"], 3),
                         guard_med=np.median(b), guard_mean=b.mean(),
                         d_v4_med=np.median(b - v4n), d_v4_mean=np.mean(b - v4n),
                         ctrl_family=fam, d_fam_native_med=np.median(b - fam_native[fam]) if fam in fam_native else np.nan))
    gr = pd.DataFrame(rows).sort_values(["variant", "poss_pm"])
    gr.to_csv(os.path.join(OUT, "guard_rhythm.csv"), index=False)
    print("\n--- guard vs rhythm (19 blocks, ref_self; d_v4 = paired vs v4 native) ---", flush=True)
    print(gr.round(4).to_string(index=False), flush=True)

    # paired matched comparisons and bootstrap over the 19 blocks
    def key_of(variant, temp):
        return f"{variant}@{float(temp):.6f}"

    def paired(a, b):
        return np.array(cache[a]["blocks"]) - np.array(cache[b]["blocks"])

    def matched_key(variant, t_):
        return [k for k, c in cache.items() if c["variant"] == variant and c["role"] == f"matched_{t_}"][0]

    def native_key(variant):
        return key_of(variant, NATIVE_T[variant])

    pairs = [
        # raw comparisons at native settings
        ("R_both native - v6 native", native_key("R_both"), native_key("v6")),
        # rhythm-matched comparisons (v6 family as control)
        ("R_both native (2.63) - v6 @2.63 (matched)", native_key("R_both"), matched_key("v6", 2.63)),
        ("R_both @2.4 - v6 @2.4 (matched)", matched_key("R_both", 2.4), matched_key("v6", 2.4)),
        ("R_both @2.11 - v6 native (2.11, matched)", matched_key("R_both", 2.11), native_key("v6")),
        # v6 rhythm effect and exp048-style discounts
        ("v6 @2.63 - v6 native (rhythm effect on v6)", matched_key("v6", 2.63), native_key("v6")),
        ("v6 @2.9 - v6 native (rhythm effect on v6)", matched_key("v6", 2.9), native_key("v6")),
        ("v6 @2.4 - v6 native (rhythm effect on v6)", matched_key("v6", 2.4), native_key("v6")),
        ("R_both native - v6 native, minus v4 rhythm effect at 2.63 (exp048 discount)",
         native_key("R_both"), None),
        ("v6 native - v4 native", native_key("v6"), native_key("v4")),
        ("v5 t0.4 - v4 native (raw)", key_of("v5", 0.4), native_key("v4")),
        ("v5 t0.4 - v4 @2.34 (exp048 discount for v5)", key_of("v5", 0.4), matched_key("v4", 2.34)),
        ("v5 t0.85 - v4 native (raw)", key_of("v5_t085", 0.85), native_key("v4")),
    ]
    # exp048 discount for R_both: (R_both - v4 native) minus (v4 at its matched rhythm - v4 native)
    # = R_both - v4 @2.63 (same v4 native reference). Expressed as a pair with v4 @2.63.
    pairs = [(l, a, b) if b is not None else (l.replace("minus v4 rhythm effect at 2.63 (exp048 discount)",
              "- v4 @2.63 (exp048 discount, v4 control)"), a, matched_key("v4", 2.63))
             for l, a, b in pairs]

    rng = np.random.default_rng(0)
    boot_rows = []
    print("\n--- paired differences over 19 blocks; bootstrap 1000 resamples of blocks (95% CI on mean) ---",
          flush=True)
    for label, a, b in pairs:
        d = paired(a, b)
        idx = rng.integers(0, len(d), size=(1000, len(d)))
        bm = d[idx].mean(1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        boot_rows.append(dict(comparison=label, a=a, b=b, mean=d.mean(), median=np.median(d), ci_lo=lo, ci_hi=hi,
                              share_blocks_a_lower=np.mean(d < -1e-9), n_blocks=len(d)))
        print(f"  {label:<78} mean {d.mean():+.4f}  median {np.median(d):+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
              f"a<b on {np.mean(d < -1e-9):.0%} of blocks", flush=True)
    pd.DataFrame(boot_rows).to_csv(os.path.join(OUT, "bootstrap.csv"), index=False)
    log(f"done; peak RSS {peak_rss_mb():.0f} MB")


if __name__ == "__main__":
    main()
