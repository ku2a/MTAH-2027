"""Synthetic labels only: illustrate why frame accuracy is not possession quality."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "more-than-a-hack-2027" / "evaluation"))
import possession_metrics as pm


def main():
    truth = np.tile(np.concatenate([np.full(n, label) for label, n in
        [(pm.D, 50), (pm.H, 250), (pm.A, 200), (pm.D, 100),
         (pm.H, 150), (pm.A, 250), (pm.D, 75)]]), 10)
    cases = {"perfect": truth.copy()}
    for delay in (1, 8, 25, 50):
        cases[f"delay_{delay}_frames"] = np.r_[np.repeat(truth[0], delay), truth[:-delay]]
    fragmented = truth.copy()
    positions = np.arange(80, len(truth), 80)
    positions = positions[np.isin(truth[positions], [pm.H, pm.A])]
    fragmented[positions] = 1 - fragmented[positions]
    cases["isolated_team_errors"] = fragmented
    result = {"kind": "synthetic demonstration, not match performance", "cases": {}}
    for name, prediction in cases.items():
        score = pm.evaluate(truth, prediction)
        result["cases"][name] = {k: score[k] for k in
            ["macro_f1", "spell_f1_mean", "accuracy", "fragmentation", "n_pred_spells"]}
    path = ROOT / "out" / "multimodal" / "metric_sensitivity.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
