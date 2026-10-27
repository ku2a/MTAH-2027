"""Check the new saved-model inference without reading challenge ground truth."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"out"/"controlnet"


def hashes():
    return {p.stem:hashlib.sha256(p.read_bytes()).hexdigest() for p in (BASE/"results").glob("*.csv")}


def main():
    before=hashes()
    assert set(before)=={"control_selected","previous_tcn","baseline_preserved"}
    manifest=json.loads((BASE/"prediction_manifest.json").read_text(encoding="utf-8"))
    assert before==manifest["hashes"]
    for name in before:
        table=pd.read_csv(BASE/"results"/f"{name}.csv")
        assert np.array_equal(table["frame"],np.arange(199319))
        assert set(table["label"])<=set("HADX")
    with np.load(BASE/"probabilities.npz") as cache:
        p=cache["selected"]
        assert np.isfinite(p).all()
        np.testing.assert_allclose(p.sum(1),1,atol=1e-5)
    assert (BASE/"results"/"previous_tcn.csv").read_bytes()==(ROOT/"out/supervised/results/external_selected.csv").read_bytes()
    subprocess.run([sys.executable,"-m","mtah_2027.control_models","predict"],check=True)
    assert before==hashes(),"Non-deterministic saved-model inference"
    test=subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-v"],capture_output=True,text=True)
    print(test.stdout+test.stderr)
    assert test.returncode==0
    result={"passed":True,"valid_csvs":3,"frames":199319,"identical_regeneration":True,"unit_tests":12,"hashes":before}
    (BASE/"verification.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
