"""Evaluate T7_future with the official validator and scorer (verification only).
Writes to out/explore/exp031/submission_T7_future.csv and out/explore/exp031/eval/.
"""
import os
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import make_submission as ms
from common import pm, OFF

EXP_DIR = os.path.join(ROOT, "out", "explore", "exp031")
v4_cache_path = os.path.join(EXP_DIR, "v4_cache.npz")
z_v4 = np.load(v4_cache_path)
periods = [(int(p[0]), int(p[1])) for p in z_v4["periods"]]

from hmmlib import Ctx
import featlib
featlib.PLAY = periods
featlib.HALVES = periods
ctx = Ctx()

p_free_t7 = np.load(os.path.join(EXP_DIR, "p_free_T7_future.npy"))
p_vis_t7 = ms._sigmoid(ms._logit(z_v4["p_ball"]) + ms._logit(p_free_t7) - ms._logit(ctx.prior))

m_t7 = dict(
    tr=ctx.tr, ctx=ctx, periods=periods,
    p_both=z_v4["p_both"], p_free=p_free_t7, p_ball=z_v4["p_ball"],
    p_vis=p_vis_t7, temp=0.85, p_dead=z_v4["p_dead"], ball_out=z_v4["ball_out"]
)

pred = ms.decode(m_t7, ctx.bv)
csv_path = os.path.join(EXP_DIR, "submission_T7_future.csv")
LABELS = np.array(list("HADX"))
with open(csv_path, "w") as f:
    f.write("frame,label\n")
    f.writelines(f"{i},{LABELS[c]}\n" for i, c in enumerate(pred))
print(f"Wrote {csv_path} ({len(pred)} rows)")

eval_dir = os.path.join(EXP_DIR, "eval")
os.makedirs(eval_dir, exist_ok=True)

# 1. Official validation
val_script = os.path.join(OFF, "evaluation", "validate_submission.py")
res_val = subprocess.run(
    ["uv", "run", "python", val_script, csv_path],
    capture_output=True, text=True
)
print("validate_submission stdout:", res_val.stdout.strip())
if res_val.stderr:
    print("validate_submission stderr:", res_val.stderr.strip())

# 2. Official evaluation
eval_script = os.path.join(OFF, "evaluation", "run_evaluation.py")
eval_cmd = [
    "uv", "run", "python", eval_script,
    "--results", EXP_DIR,
    "--out", eval_dir
]
res_eval = subprocess.run(eval_cmd, capture_output=True, text=True, cwd=OFF)
print("run_evaluation stdout:\n", res_eval.stdout.strip())
if res_eval.stderr:
    print("run_evaluation stderr:\n", res_eval.stderr.strip())
