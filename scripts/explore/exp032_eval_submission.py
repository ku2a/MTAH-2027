"""exp-032: Export T5_iso submission CSV to out/explore/exp032/results/ and run official validation and scoring."""
import hashlib
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

import featlib
from hmmlib import Ctx, pm
import make_submission as ms

OUT_DIR = os.path.join(ROOT, "out", "explore", "exp032")
CACHE_FILE = os.path.join(OUT_DIR, "v4_cache.npz")
RESULTS_DIR = os.path.join(OUT_DIR, "results")
EVAL_DIR = os.path.join(OUT_DIR, "eval")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)

# 1. Load cache
print(f"Loading cache from {CACHE_FILE}...")
c = np.load(CACHE_FILE)
periods = [tuple(int(x) for x in p) for p in c["periods"]]
featlib.PLAY = periods
featlib.HALVES = periods
ctx = Ctx()
m = dict(
    tr=ctx.tr,
    ctx=ctx,
    periods=periods,
    p_both=c["p_both"],
    p_free=c["p_free"],
    p_vis=c["p_vis"],
    temp=float(c["temp"]),
    p_dead=c["p_dead"],
    ball_out=c["ball_out"],
)

# 2. Fit IsotonicRegression out-of-fold
trn_mask = ctx.lab["train"]
y_team = (ctx.lab["team"] == 1).astype(float)

p_free_iso = np.full(ctx.N, np.nan, np.float32)
p_vis_iso = np.full(ctx.N, np.nan, np.float32)

for k in range(5):
    fit_trn = trn_mask & (ctx.fold != k)
    held_te = ctx.play & (ctx.fold == k)

    iso_free = IsotonicRegression(out_of_bounds="clip", y_min=1e-3, y_max=1 - 1e-3)
    iso_free.fit(m["p_free"][fit_trn], y_team[fit_trn])
    p_free_iso[held_te] = iso_free.predict(m["p_free"][held_te])

    iso_vis = IsotonicRegression(out_of_bounds="clip", y_min=1e-3, y_max=1 - 1e-3)
    iso_vis.fit(m["p_vis"][fit_trn], y_team[fit_trn])
    p_vis_iso[held_te] = iso_vis.predict(m["p_vis"][held_te])

m_iso = dict(m, p_vis=p_vis_iso, p_free=p_free_iso, temp=1.0)
pred = ms.decode(m_iso, ctx.bv)

# 3. Write CSV
csv_path = os.path.join(RESULTS_DIR, "submission_exp032_t5_iso.csv")
with open(csv_path, "w") as f:
    f.write("frame,label\n")
    f.writelines(f"{i},{ms.LABELS[c]}\n" for i, c in enumerate(pred))

sha = hashlib.sha256(open(csv_path, "rb").read()).hexdigest()
print(f"Wrote {csv_path}: sha256 {sha[:16]}...")

# 4. Run official validator
val_script = os.path.join(ROOT, "docs", "more-than-a-hack-2027", "evaluation", "validate_submission.py")
print("\n--- Running validate_submission.py ---")
subprocess.run([sys.executable, val_script, csv_path], check=True)

# 5. Run official scorer
eval_script = os.path.join(ROOT, "docs", "more-than-a-hack-2027", "evaluation", "run_evaluation.py")
print("\n--- Running run_evaluation.py ---")
subprocess.run([
    sys.executable, eval_script,
    "--results", RESULTS_DIR,
    "--out", EVAL_DIR,
], check=True)
