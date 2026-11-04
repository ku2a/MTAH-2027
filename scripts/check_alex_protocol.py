"""Synthetic regression checks for public-label isolation and period-aware metrics."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/explore'),str(ROOT/'src')]
import numpy as np
import common
from alex_external_eval import metrics
from external_metrics import dead_episodes_by_period


def main():
    old_loader=common.atd.load
    old_reader=common.pm.read_label_csv
    old_env=os.environ.get('MTAH_ALLOW_PUBLIC_GT')
    try:
        os.environ['MTAH_ALLOW_PUBLIC_GT']='0'
        common.atd.load=lambda: SimpleNamespace(n_frames=100)
        def prohibited(*args,**kwargs):
            raise AssertionError('Public labels were opened during generation')
        common.pm.read_label_csv=prohibited
        assert np.all(common.gt_codes()==3)
    finally:
        common.atd.load=old_loader
        common.pm.read_label_csv=old_reader
        if old_env is None: os.environ.pop('MTAH_ALLOW_PUBLIC_GT',None)
        else: os.environ['MTAH_ALLOW_PUBLIC_GT']=old_env
    print('PASS: public-label opt-in guard, using synthetic tracking only.')
    truth=np.r_[np.zeros(50,np.int8),np.ones(50,np.int8)]
    pred=truth.copy();pred[25:75]=3
    result=metrics(truth,pred,[(0,50),(50,100)])
    assert result['spellF1']==1 and result['n_pred']==2 and result['macroF1']<1
    print('PASS: per-half X filling preserves spells; macroF1 penalizes abstentions.')
    dead=np.ones(100,bool)
    result=dead_episodes_by_period(dead,dead,dead,[(0,50),(50,100)])
    assert result['n_true']==2 and result['n_pred']==2 and result['f1']==1
    print('PASS: dead episodes never merge across halves.')


if __name__=='__main__': main()
