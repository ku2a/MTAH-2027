"""KD2 (Suite K): Erlang-k duration model for H and A in the joint H/A/D Viterbi (emissions fixed = v7deg).

H and A are k chained substates (H1 -> ... -> Hk). Per-substate advance probability p_k = k * p_exit * f
where p_exit = p_sw + p_stop of the current decoder (mean H/A run 15 s at f = 1; f scales the exit RATE, so
f = 1.4 means more switches). Exits to A_1 / D_1 happen only from H_k (no leak from intermediate substates),
split in the current proportion p_sw : p_stop. D chain (min 4 s + loop) and D -> H_1 / A_1 (p_end/2 each)
unchanged. Initial state: every substate of H and A with the plain emission (as viterbi3 starts in H or A).
k = 1, f = 1 is the viterbi3 graph. Collapse to H/A by class after Viterbi.

    uv run python scripts/explore/kd2_erlang.py sanity
    uv run python scripts/explore/kd2_erlang.py run
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import kd2_common as kc  # noqa: E402

KS = (1, 2, 3, 4, 6)
FS = (0.7, 1.0, 1.4)


def erlang_graph(k, f, ppm=kc.PPM, stops=kc.STOPS, min_dead_s=kc.MIN_DEAD_S, mean_dead_s=15.0):
    p_sw, p_stop = ppm / 60 / kc.FPS, stops / 60 / kc.FPS
    m = max(int(min_dead_s * kc.FPS), 1)
    p_end = 1.0 / max((mean_dead_s - min_dead_s) * kc.FPS, 1.0)
    p_exit = (p_sw + p_stop) * f
    pk = k * p_exit
    g = kc.Graph()
    sub = {c: [g.add(c, 0.0) for _ in range(k)] for c in (0, 1)}
    dch = [g.add(2, np.log(p_stop) if j == 0 else -np.inf) for j in range(m)]
    for c in (0, 1):
        o = 1 - c
        for j, s in enumerate(sub[c]):
            g.edge(s, s, 1 - pk)                               # stay
            if j > 0:
                g.edge(s, sub[c][j - 1], pk)                   # advance
        g.edge(sub[o][0], sub[c][-1], pk * p_sw / (p_sw + p_stop))   # switch team
        g.edge(dch[0], sub[c][-1], pk * p_stop / (p_sw + p_stop))    # stop
        g.edge(sub[c][0], dch[-1], p_end / 2)                  # D end -> team c
    for j in range(1, m):
        g.edge(dch[j], dch[j - 1], 1.0)
    g.edge(dch[-1], dch[-1], 1 - p_end)
    return g.finalize()


def key_list():
    return kc.TUNE + kc.DFL_TEST + kc.METRICA


def sanity():
    import pandas as pd
    ref = pd.read_csv(os.path.join(kc.ROOT, "out", "explore", "exp068", "dfl_judge.csv"))
    ref = ref[ref.variant == "v7deg"].set_index("gid")["sf1"]
    rv3 = pd.read_csv(os.path.join(kc.ROOT, "out", "explore", "exp068", "metrica", "rv3.csv"))
    rv3 = rv3[(rv3.variant == "v7deg") & (rv3.game != "mean3")].set_index("game")["aln_cross"]
    g1 = erlang_graph(1, 1.0)
    for key in ("J03WMX", "M1", "M2", "M3"):
        t0 = time.time()
        ctx = kc.get_ctx(key)
        u = ctx["units"][0]
        t1 = time.time()
        a = kc.decode_v3(u["pt"], ctx["pdead"], ctx["prior"], ctx["periods"], u["vis"], ctx["ball_out"])
        t2 = time.time()
        b = kc.decode_graph(g1, u["pt"], ctx["pdead"], ctx["prior"], ctx["periods"], u["vis"], ctx["ball_out"])
        t3 = time.time()
        res = kc.eval_match(ctx, kc.graph_decoder(g1))
        r = ref[key] if key in ref.index else rv3[key[1:]]
        print(f"{key}: frames differing viterbi3 vs graph(k=1) on first mask: {int((a != b).sum())}/{len(a)}; "
              f"prep {t1 - t0:.1f}s viterbi3 {t2 - t1:.1f}s graph {t3 - t2:.1f}s; "
              f"sf1 graph {res['sf1']:.4f} vs reference {r:.4f}", flush=True)
        del ctx


def run():
    ctx_store = {}
    rows = {}
    points = [(k, f) for k in KS for f in FS]
    t0 = time.time()
    for key in key_list():           # match-major so each context is loaded once
        rows[("v7deg", "ref", key)] = kc.cached_eval("kd2ref", "viterbi3", key, kc.v3_decoder, ctx_store)
        for k, f in points:
            tag = f"k{k}_f{f}"
            rows[("erlang", tag, key)] = kc.cached_eval(
                "erlang", tag, key, lambda k=k, f=f: kc.graph_decoder(erlang_graph(k, f)), ctx_store)
        print(f"{key} done [{time.time() - t0:.0f}s]", flush=True)
    return rows


def report(rows):
    import pandas as pd
    tab = []
    for k in KS:
        for f in FS:
            tag = f"k{k}_f{f}"
            res = {key: rows[("erlang", tag, key)] for key in key_list()}
            tab.append(dict(k=k, f=f, **kc.summarize(res), poss=np.mean([res[x]["poss_pm"] for x in kc.TUNE])))
    df = pd.DataFrame(tab)
    ref = {key: rows[("v7deg", "ref", key)] for key in key_list()}
    print("v7deg ref group means:", {a: round(b, 4) for a, b in kc.summarize(ref).items()})
    print(df.round(4).to_string(index=False))
    best = df.loc[df["tune"].idxmax()]
    print("best on tune:", dict(best.round(4)))
    df.to_csv(os.path.join(kc.OUT, "kd2_grid.csv"), index=False)


if __name__ == "__main__":
    if sys.argv[1] == "sanity":
        sanity()
    else:
        report(run())
