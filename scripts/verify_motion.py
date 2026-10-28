"""Verify the robust-motion experiment without reading challenge ground truth."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"out/motion"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    expected=json.loads((BASE/"prediction_manifest.json").read_text())["hashes"]
    original=digest(ROOT/"out/submission.csv")
    previous={p.name:digest(p) for p in (ROOT/"out/structured/results").glob("*.csv")}
    assert set(expected)=={"motion_selected","motion_without_graph","motion_graph_max","previous_selected","previous_graph_max"}
    for name,sha in expected.items():
        path=BASE/"results"/f"{name}.csv"
        assert digest(path)==sha
        table=pd.read_csv(path)
        assert list(table.columns)==["frame","label"]
        assert np.array_equal(table.frame,np.arange(199319))
        assert set(table.label)<=set("HADX")
    subprocess.run([sys.executable,"-m","mtah_2027.motion_possession","predict"],check=True,cwd=ROOT)
    assert expected=={name:digest(BASE/"results"/f"{name}.csv") for name in expected}
    assert original==digest(ROOT/"out/submission.csv")
    assert previous=={p.name:digest(p) for p in (ROOT/"out/structured/results").glob("*.csv")}
    with np.load(BASE/"probabilities.npz") as z:
        assert np.isfinite(z["probabilities"]).all()
        np.testing.assert_allclose(z["probabilities"].sum(1),1,atol=1e-5)
    tests=subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-v"],capture_output=True,text=True,cwd=ROOT)
    print(tests.stdout+tests.stderr)
    assert tests.returncode==0
    count=int(re.search(r"Ran (\d+) tests",tests.stderr).group(1))
    result={"passed":True,"unit_tests":count,"exact_saved_model_regeneration":True,
            "previous_outputs_preserved":True,"files":len(expected),"rows":199319,"hashes":expected}
    (BASE/"verification.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
