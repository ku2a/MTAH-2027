"""KD4 (Suite K): constraint-aware Viterbi (emissions fixed = v7deg; only the transition graph changes).

States: H chain (h_1..h_mh, class H), A chain, D|H chain and D|A chain (d_1..d_md, class D; the suffix is the
team before the stoppage). Chains enforce hard minimum durations (mh, md frames); the last state of a chain
loops. From the last H state: to A (rate r_HA * s), to D|H (r_HD * s); from the last D|H state: to H with
probability q_same, to A with 1 - q_same, at hazard r_D (D|A mirrored).
(a) rates and q_same are the maximum-likelihood estimates (events / exposure frames at 25 Hz, H and A pooled)
    from provider labels (X filled) of the DFL-tune matches; s is one global factor on the H/A exit rates
    (the D exit hazard is not scaled).
(b) minimum durations, (c) team memory through D (q ML vs 0.5 = no memory, as the current p_end/2 each).
Initial state: last H / A state (plain emission), first D|H / D|A state with log r_HD.

    uv run python scripts/explore/kd4_constrained.py run
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import kd1_durations as k1  # noqa: E402
import kd2_common as kc  # noqa: E402
from common import pm  # noqa: E402

SCALES = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)   # 0.1 / 0.25 are an extension of the preregistered grid
MIN_D = (0.0, 0.2, 0.4, 0.8, 4.0)                 # 4.0 = current decoder
MIN_HA = (0.0, 0.2, 0.4, 0.8)
KEYS = kc.TUNE + kc.DFL_TEST + kc.METRICA


def estimate_rates():
    from exp057_dfl_judge import load_match
    cnt = dict(HA=0, HD=0, frames_ha=0, D_exits=0, frames_d=0, D_same=0, D_other=0, runs_D=0)
    for gid in kc.TUNE:
        d = load_match(gid)
        runs = k1.runs_of(d["gt_fill"], d["periods"])
        for i, (s, e, st, pi) in enumerate(runs):
            L = e - s
            nxt = runs[i + 1] if i + 1 < len(runs) and runs[i + 1][3] == pi else None
            if st != pm.D:
                cnt["frames_ha"] += L
                if nxt is not None:
                    cnt["HA" if nxt[2] != pm.D else "HD"] += 1
            else:
                cnt["frames_d"] += L
                cnt["runs_D"] += 1
                prv = runs[i - 1] if i > 0 and runs[i - 1][3] == pi else None
                if nxt is not None:
                    cnt["D_exits"] += 1
                    if prv is not None and nxt[2] != pm.D:
                        cnt["D_same" if nxt[2] == prv[2] else "D_other"] += 1
    r = dict(r_HA=cnt["HA"] / cnt["frames_ha"], r_HD=cnt["HD"] / cnt["frames_ha"],
             r_D=cnt["D_exits"] / cnt["frames_d"], q_same=cnt["D_same"] / (cnt["D_same"] + cnt["D_other"]))
    return r, cnt


def kd4_graph(rates, scale, min_ha_s, min_d_s, q_same=None):
    mh = max(int(round(min_ha_s * kc.FPS)), 1)
    md = max(int(round(min_d_s * kc.FPS)), 1)
    q = rates["q_same"] if q_same is None else q_same
    r_ha, r_hd, r_d = rates["r_HA"] * scale, rates["r_HD"] * scale, rates["r_D"]
    g = kc.Graph()
    ch = {c: [g.add(c, 0.0 if j == mh - 1 else -np.inf) for j in range(mh)] for c in (0, 1)}
    dch = {c: [g.add(2, np.log(r_hd) if j == 0 else -np.inf) for j in range(md)] for c in (0, 1)}
    for c in (0, 1):
        o = 1 - c
        for j in range(1, mh):
            g.edge(ch[c][j], ch[c][j - 1], 1.0)
        g.edge(ch[c][-1], ch[c][-1], 1 - r_ha - r_hd)
        g.edge(ch[o][0], ch[c][-1], r_ha)
        g.edge(dch[c][0], ch[c][-1], r_hd)
        for j in range(1, md):
            g.edge(dch[c][j], dch[c][j - 1], 1.0)
        g.edge(dch[c][-1], dch[c][-1], 1 - r_d)
        g.edge(ch[c][0], dch[c][-1], r_d * q)
        g.edge(ch[o][0], dch[c][-1], r_d * (1 - q))
    return g.finalize()


def run():
    rates, cnt = estimate_rates()
    print("counts (DFL-tune provider labels):", cnt)
    print("ML rates:", {k: round(v, 5) for k, v in rates.items()},
          f"| mean H/A run {1 / ((rates['r_HA'] + rates['r_HD']) * kc.FPS):.1f} s, mean D {1 / (rates['r_D'] * kc.FPS):.1f} s")
    ctx_store, rows, t0 = {}, {}, time.time()

    def points(stage_points):
        for key in KEYS:
            for tag, mk in stage_points:
                rows[(tag, key)] = kc.cached_eval("kd4", tag, key, mk, ctx_store)
        print(f"stage done [{time.time() - t0:.0f}s]", flush=True)

    def tune_score(tag):
        return float(np.mean([rows[(tag, k)]["sf1"] for k in kc.TUNE]))

    def line(tag):
        res = {k: rows[(tag, k)] for k in KEYS}
        return dict(point=tag, **kc.summarize(res), poss=np.mean([res[x]["poss_pm"] for x in kc.TUNE]))

    # (a) scale grid with current minima (D 4 s, H/A 1 frame)
    sa = [(f"a_s{s}", lambda s=s: kc.graph_decoder(kd4_graph(rates, s, 0.0, 4.0))) for s in SCALES]
    points(sa)
    tab = pd.DataFrame([line(t) for t, _ in sa])
    print(tab.round(4).to_string(index=False))
    s_best = SCALES[int(np.argmax([tune_score(t) for t, _ in sa]))]
    print("best scale on tune:", s_best)
    # (b) + (c): minimum durations x team memory at the best scale
    sb = []
    for qm in ("ML", "half"):
        for md_ in MIN_D:
            for mh_ in MIN_HA:
                sb.append((f"b_s{s_best}_mD{md_}_mHA{mh_}_q{qm}",
                           lambda md_=md_, mh_=mh_, qm=qm: kc.graph_decoder(
                               kd4_graph(rates, s_best, mh_, md_, None if qm == "ML" else 0.5))))
    points(sb)
    tab = pd.DataFrame([line(t) for t, _ in sb])
    print(tab.round(4).to_string(index=False))
    best = max(sb, key=lambda x: tune_score(x[0]))[0]
    print("best KD4 point on tune:", best)
    tab.to_csv(os.path.join(kc.OUT, "kd4_grid.csv"), index=False)
    pd.DataFrame([line(t) for t, _ in sa]).to_csv(os.path.join(kc.OUT, "kd4_grid_scale.csv"), index=False)


if __name__ == "__main__":
    run()
