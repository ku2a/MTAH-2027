"""Final KD2 / KD4 report from the per-point caches (chosen points fixed on DFL-tune)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import kd2_common as kc  # noqa: E402

C = kc.CACHE
V = {"v7deg": ("kd2ref", "viterbi3"), "KD2 k2 f1.0": ("erlang", "k2_f1.0"),
     "KD4 chosen (qhalf)": ("kd4", "b_s0.1_mD0.0_mHA0.8_qhalf"), "KD4 chosen (qML)": ("kd4", "b_s0.1_mD0.0_mHA0.8_qML")}
KEYS = kc.TUNE + kc.DFL_TEST + kc.METRICA
R = {n: {k: json.load(open(f"{C}/{v[0]}__{v[1]}__{k}.json")) for k in KEYS} for n, v in V.items()}
oos = kc.DFL_TEST + kc.METRICA
print("sf1 per out-of-sample match")
print("match".ljust(10), *[n.ljust(20) for n in V])
for k in KEYS:
    print(k.ljust(10), *[f"{R[n][k]['sf1']:.4f}".ljust(20) for n in V])
for n in list(V)[1:]:
    d = np.array([R[n][k]["sf1"] - R["v7deg"][k]["sf1"] for k in oos])
    dd = np.array([R[n][k]["sf1"] - R["v7deg"][k]["sf1"] for k in kc.DFL_TEST])
    dm = np.array([R[n][k]["sf1"] - R["v7deg"][k]["sf1"] for k in kc.METRICA])
    d7 = np.array([R[n][k]["sf1"] - R["v7deg"][k]["sf1"] for k in kc.TUNE + kc.DFL_TEST])
    print(f"{n}: oos5 delta {d.mean():+.4f} W/L {int((d>0).sum())}/{int((d<0).sum())}; DFL-test {dd.mean():+.4f} "
          f"Metrica {dm.mean():+.4f}; dfl7 {d7.mean():+.4f}; deltas {np.round(d, 4).tolist()}")
print("\nsecondary (mean over groups): poss/min, recall <2 / 2-5 / >=5 s, fusion % (pooled)")
for n in V:
    for gname, gk in (("DFL7", kc.TUNE + kc.DFL_TEST), ("DFL-test", kc.DFL_TEST), ("Metrica", kc.METRICA)):
        m = lambda f: np.mean([R[n][k][f] for k in gk])  # noqa: E731
        fl = sum(R[n][k]["n_long"] for k in gk)
        fc = sum(R[n][k]["n_chg"] for k in gk)
        print(f"{n:20s} {gname:9s} poss {m('poss_pm'):.2f} rec {m('rec_lt2'):.3f}/{m('rec_2to5'):.3f}/{m('rec_ge5'):.3f} "
              f"fusion {100 * fc / max(fl, 1):.1f}% ({fc}/{fl})")
