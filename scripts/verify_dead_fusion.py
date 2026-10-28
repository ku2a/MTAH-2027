"""Verify deterministic inference and preservation of the frozen Motion output."""
import hashlib
import json

import numpy as np
import pandas as pd

from mtah_2027.dead_fusion import BASE, ROOT, predict


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    reference_path = ROOT / "out/motion/results/motion_selected.csv"
    output_path = BASE / "results/dead_fused.csv"
    original_hash = digest(reference_path)
    saved_hash = digest(output_path)
    predict()
    assert digest(output_path) == saved_hash, "Inference is not byte-identical"
    assert digest(reference_path) == original_hash, "Original output was modified"
    old = pd.read_csv(reference_path)
    new = pd.read_csv(output_path)
    assert list(new.columns) == ["frame", "label"]
    assert len(new) == len(old) == 199319
    np.testing.assert_array_equal(new.frame, np.arange(len(new)))
    assert set(new.label) <= set("HADX")
    np.testing.assert_array_equal(new.label == "X", old.label == "X")
    both_live = new.label.isin(["H", "A"]) & old.label.isin(["H", "A"])
    np.testing.assert_array_equal(new.label[both_live], old.label[both_live])
    result = {"byte_identical_replay": True, "reference_unchanged": True,
              "live_team_decisions_preserved": True, "rows": len(new), "sha256": saved_hash}
    (BASE / "verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
