"""exp-030: Official half boundaries + whistle extends stoppages (ideas 0.4 and D-T7).

Part A: Official period boundaries (common.HALVES + featlib.KICKOFF_2H)
  - A1: v4_offdec (v4 build with detected periods, decoded with official periods)
  - A2: v4_offall (official periods everywhere: build and decode)

Part B: D-T7 whistle extends stoppages (never creates one)
  - B1: v4_whistle (detected periods + whistle extension)
  - C1: v4_off_whistle (better-by-rule of A1/A2 + whistle extension)

Usage:
    OMP_NUM_THREADS=4 uv run python scripts/explore/exp030_periods_whistle.py
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import pandas as pd

# 1. Save official boundaries BEFORE importing or running build() which overwrites them
import common
import featlib

OFFICIAL_HALVES = list(common.HALVES)  # [(11185, 90652), (110808, 190198)]
OFFICIAL_KICKOFF_2H = featlib.KICKOFF_2H  # 113742
OFFICIAL_PERIODS = [(OFFICIAL_HALVES[0][0], OFFICIAL_HALVES[0][1]),
                    (OFFICIAL_KICKOFF_2H, OFFICIAL_HALVES[1][1])]

import make_submission as ms
from common import pm, LO, HI
from deadlib import extend_only
from hmm3 import viterbi3
from whistle_detect import detect

FPS = featlib.FPS
EXP_DIR = os.path.join(ROOT, "out", "explore", "exp030")
os.makedirs(EXP_DIR, exist_ok=True)

CACHE_V4 = os.path.join(EXP_DIR, "cache_build_v4.npz")
CACHE_OFFALL = os.path.join(EXP_DIR, "cache_build_offall.npz")


def get_build_v4():
    """Build or load v4 model (detected periods)."""
    if os.path.exists(CACHE_V4):
        print(f"Loading cached v4 build from {CACHE_V4}...")
        data = np.load(CACHE_V4)
        periods = [tuple(p) for p in data["periods"]]
        featlib.PLAY = periods
        featlib.HALVES = periods
        from hmmlib import Ctx
        ctx = Ctx()
        tr = featlib.load_tracking()
        return dict(
            tr=tr,
            ctx=ctx,
            periods=periods,
            p_both=data["p_both"],
            p_free=data["p_free"],
            p_vis=data["p_vis"],
            temp=float(data["temp"]),
            p_dead=data["p_dead"],
            ball_out=data["ball_out"],
        )

    print("Building v4 model (detected periods)...")
    t0 = time.time()
    m = ms.build("v4")
    print(f"v4 build complete in {time.time() - t0:.1f}s, saving cache to {CACHE_V4}...")
    np.savez_compressed(
        CACHE_V4,
        periods=np.array(m["periods"], dtype=np.int64),
        p_both=m["p_both"],
        p_free=m["p_free"],
        p_vis=m["p_vis"],
        temp=float(m["temp"]),
        prior=float(m["ctx"].prior),
        p_dead=m["p_dead"],
        ball_out=m["ball_out"],
    )
    return m


def get_build_offall():
    """Build or load v4 model with official periods monkeypatched."""
    if os.path.exists(CACHE_OFFALL):
        print(f"Loading cached offall build from {CACHE_OFFALL}...")
        data = np.load(CACHE_OFFALL)
        periods = [tuple(p) for p in data["periods"]]
        featlib.PLAY = periods
        featlib.HALVES = periods
        from hmmlib import Ctx
        ctx = Ctx()
        tr = featlib.load_tracking()
        return dict(
            tr=tr,
            ctx=ctx,
            periods=periods,
            p_both=data["p_both"],
            p_free=data["p_free"],
            p_vis=data["p_vis"],
            temp=float(data["temp"]),
            p_dead=data["p_dead"],
            ball_out=data["ball_out"],
        )

    print("Building offall model (official periods monkeypatched)...")
    t0 = time.time()
    orig_detect = ms.detect_periods
    try:
        ms.detect_periods = lambda *args, **kwargs: OFFICIAL_PERIODS
        m = ms.build("v4")
    finally:
        ms.detect_periods = orig_detect

    print(f"offall build complete in {time.time() - t0:.1f}s, saving cache to {CACHE_OFFALL}...")
    np.savez_compressed(
        CACHE_OFFALL,
        periods=np.array(m["periods"], dtype=np.int64),
        p_both=m["p_both"],
        p_free=m["p_free"],
        p_vis=m["p_vis"],
        temp=float(m["temp"]),
        prior=float(m["ctx"].prior),
        p_dead=m["p_dead"],
        ball_out=m["ball_out"],
    )
    return m


def decode_whistle(m, vis, wh):
    """Decoder with strong whistle extend_only evidence (D-T7)."""
    out = vis & m["ball_out"]
    s_ = pd.Series(out)
    out &= s_.groupby(s_.ne(s_.shift()).cumsum()).transform("size").values >= featlib.FPS // 2
    evidence = out | wh
    p_team = np.where(vis, m["p_vis"], m["p_free"])
    pred = np.full(len(vis), 3, np.int8)
    kw = dict(temp_t=m["temp"], **ms.D_PARAMS)
    for a, b in m["periods"]:
        first = viterbi3(p_team[a:b], m["p_dead"][a:b], m["ctx"].prior, ms.PRIOR_D, **kw)
        force = extend_only(evidence[a:b], first == 2, 5 * featlib.FPS)
        pred[a:b] = viterbi3(p_team[a:b], m["p_dead"][a:b], m["ctx"].prior, ms.PRIOR_D, force_dead=force, **kw)
    (_, end1), (ko2, _) = m["periods"]
    pred[end1:ko2] = 2  # half-time and 2nd-half line-up are dead ball
    return pred


def get_d_episodes(pred, periods):
    """Contiguous D runs inside given periods."""
    episodes = []
    for a, b in periods:
        in_d = False
        start = None
        for i in range(a, b):
            if pred[i] == 2 and not in_d:
                in_d = True
                start = i
            elif pred[i] != 2 and in_d:
                in_d = False
                episodes.append((start, i))
        if in_d:
            episodes.append((start, b))
    return episodes


def main():
    print("=" * 80)
    print("exp-030: Official half boundaries + whistle extends stoppages")
    print(f"Official HALVES: {OFFICIAL_HALVES}")
    print(f"Official KICKOFF_2H: {OFFICIAL_KICKOFF_2H}")
    print(f"Official PERIODS: {OFFICIAL_PERIODS}")
    print("=" * 80)

    # 1. Build models
    m_v4 = get_build_v4()
    ctx_v4 = m_v4["ctx"]

    # 2. Section 5 Mandatory Baseline Check
    print("\n--- Section 5: Mandatory Baseline Check ---")
    pred_v4 = ms.decode(m_v4, ctx_v4.bv)
    sub_v4_file = os.path.join(ROOT, "out", "submission", "submission_v4.csv")
    csv_v4 = pm.label_codes(pm.read_label_csv(sub_v4_file))
    reproduced = np.array_equal(pred_v4, csv_v4)
    print(f"v4 baseline check (pred_v4 == submission_v4.csv): {reproduced}")
    if not reproduced:
        raise RuntimeError("FATAL: v4 reproduction failed! Stopping as per Rule 5.")

    # 3. Build offall
    m_offall = get_build_offall()

    # 4. Prepare variants
    # A1: v4_offdec
    m_offdec = dict(m_v4, periods=OFFICIAL_PERIODS)

    # Part B: Whistle mask
    ev = detect(25)
    strong = ev[(ev.max_contrast >= 35) & (ev.max_harm >= 20) & (ev.dur_s >= 0.4)]
    strong_frames = strong.frame.values
    N = len(pred_v4)
    wh_mask = np.zeros(N, bool)
    w_del = int(round(0.4 * FPS))  # 10
    w_dur = int(round(4.0 * FPS))  # 100
    for w in strong_frames:
        s = max(0, w + w_del)
        e = min(N, w + w_dur + 1)
        wh_mask[s:e] = True

    # Build all candidate variants
    all_variants = {
        "v4": lambda v: ms.decode(m_v4, v),
        "v4_offdec": lambda v: ms.decode(m_offdec, v),
        "v4_offall": lambda v: ms.decode(m_offall, v),
        "v4_whistle": lambda v: decode_whistle(m_v4, v, wh_mask),
        "v4_offdec_whistle": lambda v: decode_whistle(m_offdec, v, wh_mask),
        "v4_offall_whistle": lambda v: decode_whistle(m_offall, v, wh_mask),
    }

    # Run harness on all candidate variants
    print("\n--- Evaluating all variants on gap-injection harness ---")
    harness_res = ctx_v4.harness(all_variants)

    # Determine C1: rule chooses between A1 and A2
    # Rule: "prefer A1 unless A2 is not worse in harness; report both anyway"
    # A2 not worse means: mean(A2) >= mean(A1)
    sF1_a1 = harness_res["v4_offdec"][1:, 0].mean()
    sF1_a2 = harness_res["v4_offall"][1:, 0].mean()
    if sF1_a2 >= sF1_a1:
        chosen_off = "v4_offall"
        chosen_off_whistle = "v4_offall_whistle"
        choice_reason = f"A2 not worse in harness ({sF1_a2:.4f} >= {sF1_a1:.4f})"
    else:
        chosen_off = "v4_offdec"
        chosen_off_whistle = "v4_offdec_whistle"
        choice_reason = f"A1 preferred as A2 is worse ({sF1_a2:.4f} < {sF1_a1:.4f})"
    print(f"\nRule selection between A1 and A2: {chosen_off} ({choice_reason})")

    # The 5 official variants requested:
    final_variants = {
        "v4": all_variants["v4"],
        "v4_offdec": all_variants["v4_offdec"],
        "v4_offall": all_variants["v4_offall"],
        "v4_whistle": all_variants["v4_whistle"],
        "v4_off_whistle": all_variants[chosen_off_whistle],
    }

    print("\n" + "=" * 80)
    print("FINAL HARNESS TABLE (Section 9 verbatim):")
    print("=" * 80)
    ctx_v4.harness(final_variants)

    # Sanity checks on the full match with the real ball
    print("\n" + "=" * 80)
    print("NO-GT SANITY METRICS (Section 6 & 9):")
    print("=" * 80)

    # Official graded mask
    graded_mask = np.zeros(N, bool)
    for a, b in OFFICIAL_HALVES:
        graded_mask[a:b] = True
    n_graded_total = graded_mask.sum()

    play_v4 = ctx_v4.play

    sanity_rows = []
    preds = {}
    for k, fn in final_variants.items():
        pred = fn(ctx_v4.bv)
        preds[k] = pred

        # Periods used for this variant
        if "off" in k:
            cur_periods = OFFICIAL_PERIODS
        else:
            cur_periods = m_v4["periods"]

        minutes = sum(b - a for a, b in cur_periods) / FPS / 60
        f_fill = pm.fill_abstentions(pred.copy(), cur_periods)
        spells = pm.possession_spells(f_fill, cur_periods)
        poss_per_min = len(spells) / minutes

        d_share = np.mean(pred[play_v4] == 2)
        h_share = np.mean(pred[play_v4] == 0)

        # D episodes inside cur_periods
        d_eps = get_d_episodes(pred, cur_periods)
        n_d_eps = len(d_eps)
        med_d_len = float(np.median([(ep[1] - ep[0]) / FPS for ep in d_eps])) if n_d_eps > 0 else 0.0

        # Differences vs v4
        diff = pred != pred_v4
        diff_count = int(diff.sum())
        diff_pct_play = float(diff[play_v4].mean() * 100)

        # Graded frames labelled X
        graded_X = int(np.sum((pred == 3) & graded_mask))

        sanity_rows.append({
            "variant": k,
            "poss_per_min": poss_per_min,
            "d_share": d_share,
            "h_share": h_share,
            "n_d_episodes": n_d_eps,
            "med_d_len_s": med_d_len,
            "diff_v4_count": diff_count,
            "diff_v4_pct": diff_pct_play,
            "graded_X": graded_X,
        })

    sanity_df = pd.DataFrame(sanity_rows)
    print(sanity_df.to_string(index=False))

    # Also report all 6 variants sanity for completeness
    for k in ("v4_offdec_whistle", "v4_offall_whistle"):
        if k not in final_variants:
            pred = all_variants[k](ctx_v4.bv)
            cur_periods = OFFICIAL_PERIODS
            minutes = sum(b - a for a, b in cur_periods) / FPS / 60
            f_fill = pm.fill_abstentions(pred.copy(), cur_periods)
            spells = pm.possession_spells(f_fill, cur_periods)
            poss_per_min = len(spells) / minutes
            d_share = np.mean(pred[play_v4] == 2)
            h_share = np.mean(pred[play_v4] == 0)
            d_eps = get_d_episodes(pred, cur_periods)
            n_d_eps = len(d_eps)
            med_d_len = float(np.median([(ep[1] - ep[0]) / FPS for ep in d_eps])) if n_d_eps > 0 else 0.0
            diff = pred != pred_v4
            diff_count = int(diff.sum())
            diff_pct_play = float(diff[play_v4].mean() * 100)
            graded_X = int(np.sum((pred == 3) & graded_mask))
            print(f"\nVariant {k} (alternative): poss/min={poss_per_min:.2f}, D_share={d_share:.3f}, H_share={h_share:.3f}, "
                  f"n_D_eps={n_d_eps}, med_len={med_d_len:.1f}s, diff_v4={diff_count} ({diff_pct_play:.1f}%), graded_X={graded_X}")

    # Part B task-specific diagnostics
    print("\n" + "=" * 80)
    print("TASK-SPECIFIC DIAGNOSTICS FOR PART B (whistle):")
    print("=" * 80)
    pred_wh = preds["v4_whistle"]
    d_eps_v4 = get_d_episodes(pred_v4, m_v4["periods"])
    d_eps_wh = get_d_episodes(pred_wh, m_v4["periods"])

    n_strong = len(strong_frames)
    # Check whistles in play
    in_play_whistles = [w for w in strong_frames if w < len(play_v4) and play_v4[w]]

    # For each strong whistle, check if it falls within 5s of a decoded D episode in v4
    near_5s_whistles = []
    shifted_whistles = []
    episode_shifts = []

    for w in strong_frames:
        # Distance to each D episode in v4
        # episode is [start, stop)
        dists = []
        for start, stop in d_eps_v4:
            if start <= w < stop:
                d = 0
            elif w < start:
                d = start - w
            else:
                d = w - (stop - 1)
            dists.append((d, start, stop))

        if len(dists):
            min_d, c_start, c_stop = min(dists, key=lambda x: x[0])
            if min_d <= 5 * FPS:
                near_5s_whistles.append((w, min_d, c_start, c_stop))
                # Check if this D episode in v4 had its start moved in v4_whistle
                # In pred_wh, find episode covering c_start
                covering_wh = [ep for ep in d_eps_wh if ep[0] <= c_start < ep[1]]
                if len(covering_wh):
                    wh_start, wh_stop = covering_wh[0]
                    shift_s = (c_start - wh_start) / FPS
                    if shift_s > 0:
                        shifted_whistles.append((w, shift_s))
                        episode_shifts.append(shift_s)

    # Unique episode shifts
    moved_episodes = 0
    unique_shifts = []
    for start, stop in d_eps_v4:
        covering_wh = [ep for ep in d_eps_wh if ep[0] <= start < ep[1]]
        if len(covering_wh):
            wh_start, wh_stop = covering_wh[0]
            shift_s = (start - wh_start) / FPS
            if shift_s > 0:
                moved_episodes += 1
                unique_shifts.append(shift_s)

    med_shift = float(np.median(unique_shifts)) if len(unique_shifts) else 0.0
    max_shift = float(np.max(unique_shifts)) if len(unique_shifts) else 0.0
    change_d_share = float(np.mean(pred_wh[play_v4] == 2) - np.mean(pred_v4[play_v4] == 2))

    print(f"Total strong whistles: {n_strong}")
    print(f"Strong whistles in play: {len(in_play_whistles)}")
    print(f"Strong whistles within 5s of a decoded D episode (v4): {len(near_5s_whistles)}")
    print(f"Whistles within 5s that get the D start moved: {len(shifted_whistles)}")
    print(f"Total D episodes in v4: {len(d_eps_v4)}")
    print(f"Total D episodes in v4_whistle: {len(d_eps_wh)} (must not increase: {len(d_eps_wh) <= len(d_eps_v4)})")
    print(f"Number of D episodes with start moved earlier: {moved_episodes}")
    print(f"Median shift of D start (s): {med_shift:.2f}")
    print(f"Max shift of D start (s): {max_shift:.2f}")
    print(f"Change in D share over play: {change_d_share:+.4f}")

    # Official evaluation on public GT window for chosen variant
    print("\n" + "=" * 80)
    print(f"Official Scorer evaluation on public GT window for chosen variant: {chosen_off_whistle}")
    print("=" * 80)
    # Write submission CSV
    pred_chosen = preds["v4_off_whistle"]
    sub_path = os.path.join(EXP_DIR, "submission_v4_exp030.csv")
    with open(sub_path, "w") as f:
        f.write("frame,label\n")
        f.writelines(f"{i},{ms.LABELS[c]}\n" for i, c in enumerate(pred_chosen))
    print(f"Wrote {sub_path} ({len(pred_chosen)} frames)")

    # Validate submission
    table = pm.read_label_csv(sub_path)
    val_reason = pm.validate_submission(table, len(pred_chosen))
    print(f"Validation check: {'OK' if val_reason is None else 'FAIL: ' + str(val_reason)}")

    # Evaluate on GT
    eval_res = pm.evaluate(ctx_v4.gt, pred_chosen)
    eval_v4 = pm.evaluate(ctx_v4.gt, pred_v4)
    print("\nPublic GT window (real ball):")
    print(f"v4:                 spellF1={eval_v4['spell_f1_mean']:.4f}, macroF1={eval_v4['macro_f1']:.4f}, spells={eval_v4['n_pred_spells']}")
    print(f"v4_off_whistle:     spellF1={eval_res['spell_f1_mean']:.4f}, macroF1={eval_res['macro_f1']:.4f}, spells={eval_res['n_pred_spells']}")


if __name__ == "__main__":
    main()
