"""Tests of alignment, missing observations and event fusion, independent of match GT."""
import unittest

import numpy as np

from mtah_2027.football_video import displaced_scores
from mtah_2027.possession_graph import associate_team,adapt_tracking
from mtah_2027.structured_possession import mix_graph,fuse_video,video_events


class StructuredTests(unittest.TestCase):
    def test_displacement_matches_official_loop(self):
        rng=np.random.default_rng(7)
        logits=rng.normal(size=(100,31)).astype(np.float32)
        displacement=rng.uniform(-6,6,100)
        p=np.exp(logits[:,:13]-logits[:,:13].max(1,keepdims=True))
        p/=p.sum(1,keepdims=True)
        expected=np.zeros((100,13),np.float32)
        for t in range(100):
            dst=int(np.clip(t-round(displacement[t]),0,99))
            expected[dst]=np.maximum(expected[dst],p[t])
        np.testing.assert_allclose(displaced_scores(logits,displacement),expected,atol=1e-7)

    def test_fragment_reassociation_and_missing_positions(self):
        points=np.full((30,2,2),np.nan,np.float32)
        points[:15,0]=np.column_stack([10+.2*np.arange(15),np.full(15,20)])
        points[15:,1]=np.column_stack([13+.2*np.arange(15),np.full(15,20)])
        points[8:10]=np.nan
        pos,seen,switches=associate_team(points)
        self.assertTrue(np.isfinite(pos).all())
        self.assertEqual(int(seen.sum()),28)
        self.assertFalse(seen[8:10].any())
        self.assertLess(np.max(np.abs(np.diff(pos[:,0,0]))),.3)
        self.assertEqual(switches,1)

    def test_orientation_and_period_separation(self):
        xy=np.zeros((100,22,2),np.float32)
        xy[:,:11]=[.2,.5];xy[:,11:]=[.8,.5]
        xy[:,:,1]+=np.tile(np.arange(11)*.02,2)
        xy[50:,:,0]=1-xy[50:,:,0]
        periods=np.r_[np.ones(50,int),np.full(50,2)]
        f,seen,left,p,_=adapt_tracking(xy,np.repeat([0,1],11),periods)
        self.assertTrue(left[:10].all())
        self.assertFalse(left[10:].any())
        self.assertTrue(np.all(f[p>0,:11,0]==-1))
        self.assertTrue(np.all(f[p>0,11:22,0]==1))
        self.assertTrue(np.isfinite(f).all())

    def test_graph_keeps_dead_probability_and_fallback(self):
        p=np.tile([.3,.5,.2],(30,1)).astype(np.float32)
        graph=np.tile([1.,0.,0.],(30,1))
        q=np.ones(30)
        np.testing.assert_array_equal(mix_graph(p,graph,q,0),p)
        np.testing.assert_allclose(mix_graph(p,graph,q,1)[:,2],p[:,2])
        np.testing.assert_allclose(mix_graph(p,graph,np.zeros(30),1),p,atol=1e-7)

    def test_event_sample_to_reference_frame(self):
        scores=np.zeros((100,3)); scores[25,1]=.9
        events=video_events(scores,np.ones(100),["BACKGROUND","OUT","PASS"])
        self.assertEqual(events,[(50,"OUT",.9)])

    def test_out_requires_end_and_never_crosses_period(self):
        p=np.tile([.5,.4,.1],(100,1))
        b=np.zeros(100); periods=np.ones(100,int)
        same,_,intervals=fuse_video(p,b,periods,[(50,"OUT",.9)])
        np.testing.assert_array_equal(same,p)
        self.assertEqual(intervals,[])
        events=[(50,"OUT",.9),(150,"THROW IN",.8)]
        fused,_,intervals=fuse_video(p,b,periods,events)
        self.assertEqual(len(intervals),1)
        self.assertTrue(np.all(fused[10:30,2]>=.8))
        np.testing.assert_allclose(fused[:,:2].sum(1)+fused[:,2],1)
        np.testing.assert_allclose(fused[10:30,0]/fused[10:30,1],1.25)
        periods[20:]=2
        fused,_,intervals=fuse_video(p,b,periods,events)
        self.assertEqual(intervals,[])

    def test_restart_with_saturated_dead_head_is_normalized(self):
        p=np.tile([0.,0.,1.],(100,1))
        fused,_,_=fuse_video(p,np.zeros(100),np.ones(100,int),[(100,"FREE KICK",.9)])
        np.testing.assert_allclose(fused.sum(1),1)
        np.testing.assert_allclose(fused[20],[.45,.45,.1])


if __name__=="__main__":
    unittest.main()
