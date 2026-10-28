"""Physical sanity checks for robust speed estimates and frame alignment."""
import unittest

import numpy as np

from mtah_2027.motion_possession import velocity,features,calibrated


class MotionTests(unittest.TestCase):
    def test_constant_speed_in_metres_per_second(self):
        xy=np.zeros((100,3,2),np.float32)
        xy[:,:,0]=np.arange(100)[:,None]/25*3/105.3
        speed=velocity(xy,np.ones(100,int))
        np.testing.assert_allclose(speed,3,atol=1e-5)

    def test_jitter_does_not_become_a_sprint(self):
        rng=np.random.default_rng(17)
        xy=np.array([.5,.5])+rng.normal(size=(1000,22,2))*[.2/105.3,.2/68]
        raw=np.linalg.norm(np.diff(xy,axis=0)*[105.3,68],axis=-1)*25
        robust=velocity(xy,np.ones(1000,int))
        self.assertGreater(np.median(raw),8)
        self.assertLess(np.nanmedian(robust),1)

    def test_absence_and_period_boundary_are_not_motion(self):
        xy=np.zeros((40,2),np.float32)
        xy[20:]=[.9,.9]
        periods=np.r_[np.ones(20,int),np.full(20,2)]
        speed=velocity(xy,periods)
        self.assertTrue(np.isnan(speed[15:25]).all())
        xy[5:10]=np.nan
        speed=velocity(xy,periods)
        self.assertTrue(np.isnan(speed[5:10]).all())

    def test_feature_team_swap_and_finite_missing_values(self):
        rng=np.random.default_rng(8)
        xy=rng.uniform(.2,.8,(100,22,2)).astype(np.float32)
        xy[25:40,:3]=np.nan
        ball=rng.uniform(.2,.8,(100,2)).astype(np.float32)
        ball[40:60]=np.nan
        teams=np.repeat([0,1],11);periods=np.ones(100,int)
        a,swap=features(xy,ball,teams,periods)
        b,_=features(xy,ball,1-teams,periods)
        self.assertEqual(a.shape,(100,70))
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_allclose(a[:,swap],b,atol=1e-6)

    def test_calibration_normalization(self):
        p=np.tile([.3,.3,.4],(10,1)).astype(np.float32)
        g=np.tile([.8,.2,0],(10,1))
        mixed=calibrated(p,g,np.ones(10),.5,.5)
        np.testing.assert_allclose(mixed.sum(1),1,atol=1e-6)
        self.assertTrue((mixed[:,2]>.4).all())
        self.assertTrue((mixed[:,0]>mixed[:,1]).all())


if __name__=="__main__":
    unittest.main()
