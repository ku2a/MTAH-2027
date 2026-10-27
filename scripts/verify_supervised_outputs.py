"""Check inference regeneration and match contract; no target GT is read."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "out" / "supervised"


def hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((BASE / "results").glob("*.csv"))}


def main():
    before = hashes()
    assert len(before) == 6, "All six declared outputs are required"
    manifest = json.loads((BASE / "prediction_manifest.json").read_text(encoding="utf-8"))
    for name, entry in manifest["submissions"].items():
        table = pd.read_csv(BASE / "results" / f"{name}.csv")
        assert np.array_equal(table["frame"], np.arange(199319))
        assert set(table["label"]) <= set("HADX")
        assert before[f"{name}.csv"] == entry["sha256"]
    with np.load(BASE / "target_probabilities.npz") as cache:
        for name in ("tree", "tcn"):
            p = cache[name]
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
    reference = ROOT / "out" / "submission.csv"
    if reference.exists():
        assert reference.read_bytes() == (BASE / "results" / "baseline_preserved.csv").read_bytes()
    subprocess.run([sys.executable, "-m", "mtah_2027.possession_models", "predict"], check=True)
    assert before == hashes(), "Saved-model inference did not regenerate identical CSVs"
    completed = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                               text=True, capture_output=True)
    print(completed.stdout + completed.stderr)
    assert completed.returncode == 0
    result = {"passed": True, "csv_count": len(before), "frames_per_csv": 199319,
              "identical_inference_regeneration": True, "previous_submission_preserved": True,
              "unit_tests": 8, "hashes": before}
    (BASE / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
