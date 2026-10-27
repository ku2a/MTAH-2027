"""Duration backtracking, future-observation symmetry and hierarchical outputs."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from mtah_2027.control_data import advanced_features, load_third
from mtah_2027.control_models import ControlNet
from mtah_2027.duration_decode import duration_prior,semimarkov


class ControlTests(unittest.TestCase):
    def test_semimarkov_preserves_sharp_known_transitions(self):
        truth=np.r_[np.zeros(20),np.ones(25),np.full(30,2)].astype(int)
        periods=np.ones(len(truth),int)
        p=np.full((len(truth),3),.005)
        p[np.arange(len(truth)),truth]=.99
        prior=duration_prior([{"y":truth,"periods":periods}])
        np.testing.assert_array_equal(semimarkov(p,periods,2,.8,prior),truth)

    def test_semimarkov_keeps_half_break_unknown(self):
        periods=np.r_[np.ones(20),np.zeros(10),np.full(20,2)].astype(int)
        truth=np.r_[np.zeros(20),np.full(10,3),np.ones(20)].astype(int)
        p=np.tile([.99,.005,.005],(50,1))
        p[30:]=[.005,.99,.005]
        prior=duration_prior([{"y":np.r_[truth,np.full(10,2)],"periods":np.r_[periods,np.full(10,2)]}])
        pred=semimarkov(p,periods,2,.8,prior)
        np.testing.assert_array_equal(pred,truth)

    def test_advanced_feature_swap_is_equivariant(self):
        rng=np.random.default_rng(12)
        xy=rng.uniform(.1,.9,(100,8,2)).astype(np.float32)
        ball=xy[:,0]+.001
        ball[30:60]=np.nan
        teams=np.r_[np.zeros(4),np.ones(4)].astype(int)
        periods=np.ones(100,int)
        x,swap,_=advanced_features(xy,ball,teams,periods)
        flipped,_,_=advanced_features(xy,ball,1-teams,periods)
        self.assertEqual(x.shape[1],60)
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_allclose(x[:,swap],flipped,atol=1e-6)

    def test_hierarchical_heads_form_valid_three_state_probabilities(self):
        torch.set_num_threads(2)
        for attention in (False,True):
            model=ControlNet(60,attention).eval()
            with torch.inference_mode():
                dead,team,boundary=model(torch.zeros(2,60,40))
                d=dead.sigmoid()
                p=torch.cat([(1-d[...,None])*team.softmax(-1),d[...,None]],-1)
            self.assertEqual(tuple(p.shape),(2,40,3))
            self.assertEqual(tuple(boundary.shape),(2,40,2))
            np.testing.assert_allclose(p.sum(-1).numpy(),1,atol=1e-6)


if __name__=="__main__":
    unittest.main()
