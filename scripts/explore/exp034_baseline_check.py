"""Baseline check for exp-034 (Common Rule 5).

Verifies that load_or_build_v4() reproduces out/submission/submission_v4.csv
byte for byte, and prints sanity metrics.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
from common import pm
import make_submission as ms
from exp032_calibration_rate import load_or_build_v4

def main():
    print("Running baseline v4 check...", flush=True)
    m, ctx = load_or_build_v4()
    pred_v4 = ms.decode(m, ctx.bv)

    v4_csv_path = os.path.join(ROOT, "out", "submission", "submission_v4.csv")
    csv_labels = pm.label_codes(pm.read_label_csv(v4_csv_path))

    identical = np.array_equal(pred_v4, csv_labels)
    print(f"v4 reproduction check: {identical}", flush=True)

    if not identical:
        diff_count = np.sum(pred_v4 != csv_labels)
        print(f"ERROR: v4 reproduction failed! Differences: {diff_count} frames", flush=True)
        sys.exit(1)

    FPS = 25
    minutes = sum(b - a for a, b in m["periods"]) / FPS / 60
    play = ctx.play
    f = pm.fill_abstentions(pred_v4.copy(), m["periods"])
    spells = pm.possession_spells(f, m["periods"])
    poss_rate = len(spells) / minutes
    d_share = float(np.mean(pred_v4[play] == 2))
    h_share = float(np.mean(pred_v4[play] == 0))
    print(f"v4 baseline sanity: {poss_rate:.2f} poss/min, D share {d_share:.3f}, H share {h_share:.3f}", flush=True)

if __name__ == "__main__":
    main()
