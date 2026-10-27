"""Verify actual experiment outputs and deterministic CSV regeneration."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "out" / "multimodal"


def hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((BASE / "results").glob("*.csv"))}


def main():
    run = json.loads((BASE / "run.json").read_text(encoding="utf-8"))
    status = {}
    with np.load(BASE / "features.npz") as features:
        times = features["times"]
        assert np.all(np.diff(times) > 0), "Non-monotonic timestamps"
        assert times[0] <= 1.1 and times[-1] >= 199319 / 25 - 3, "Incomplete coverage"
        for key in ("video", "field", "audio", "whistle", "field_coverage"):
            assert len(features[key]) == len(times), key
            assert np.isfinite(features[key]).all(), f"NaN/inf in {key}"
        assert np.all((features["whistle"] >= 0) & (features["whistle"] <= 1))
        assert features["video"].shape[1] == 768
        assert features["field"].shape[1] == 768
        assert features["audio"].shape[1] == 768
        status["feature_clips"] = len(times)
        status["whistle_score_quantiles"] = np.quantile(features["whistle"], [0, .5, .9, .99, 1]).tolist()
    for name, item in run["submissions"].items():
        path = BASE / "results" / f"{name}.csv"
        table = pd.read_csv(path)
        assert np.array_equal(table["frame"], np.arange(199319)), name
        assert set(table["label"]) <= set("HADX"), name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name
    previous = ROOT / "out" / "submission.csv"
    if previous.exists():
        assert previous.read_bytes() == (BASE / "results" / "baseline_preserved.csv").read_bytes()
        status["previous_submission_unchanged_and_identical"] = True
    before = hashes()
    subprocess.run([sys.executable, "-m", "mtah_2027.multimodal", "generate"], check=True)
    assert before == hashes(), "CSV regeneration is not deterministic"
    status["csv_regeneration_identical"] = True
    completed = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                               capture_output=True, text=True)
    print(completed.stdout + completed.stderr)
    assert completed.returncode == 0, "Unit tests failed"
    status["unit_tests"] = 4
    status["csv_files_validated"] = len(before)
    status["passed"] = True
    (BASE / "verification.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
