"""Replay the selected final fit and verify every saved weight, without overwriting it."""
import contextlib
import json

import numpy as np
import torch

from mtah_2027.motion_possession import BASE,load_game,finish_windows_cuda_training
from mtah_2027.control_models import fit


def main():
    selection=json.loads((BASE/"selection.json").read_text())
    chosen=selection["selected"]
    games=[load_game(i,chosen["width"]) for i in (1,2,3)]
    expected=torch.load(BASE/"selected.pt",map_location="cpu",weights_only=True)
    with (BASE/"training_replay.log").open("w",encoding="utf-8") as log,contextlib.redirect_stdout(log):
        model,mean,std,_,_=fit(games,False,epochs=chosen["epochs"],seed=74)
    actual=model.cpu().state_dict()
    assert all(torch.equal(actual[k],expected[k]) for k in expected)
    with np.load(BASE/"normalization.npz") as z:
        np.testing.assert_array_equal(mean,z["mean"])
        np.testing.assert_array_equal(std,z["std"])
    result={"passed":True,"exact_weights":True,"exact_normalization":True,
            "epochs":chosen["epochs"],"training_games":[1,2,3]}
    (BASE/"training_replay.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
    finish_windows_cuda_training()
