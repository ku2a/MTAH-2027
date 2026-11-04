"""Run the preserved reference recipe without random frame validation.

This is a protocol-corrected reference, not a byte-identical historical model.
The original recipe remains in make_submission.py for inspection.
"""
import functools
import argparse
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/explore'),str(ROOT/'src')]


def main():
    os.environ["MTAH_ALLOW_PUBLIC_GT"]="0"
    import sklearn.ensemble as ensemble
    original=ensemble.HistGradientBoostingClassifier
    # Historical modules import this constructor inside their training functions.
    # Disabling early stopping prevents their internal random frame holdout.
    ensemble.HistGradientBoostingClassifier=functools.partial(original,early_stopping=False)
    import dfl_emissions
    dfl_emissions.HistGradientBoostingClassifier=functools.partial(original,early_stopping=False)
    dfl_emissions.RECIPE_VERSION += '-strict-no-frame-holdout'
    import make_submission as ms
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--variant',default='v4')
    parser.add_argument('--dead-training',default='metrica')
    parser.add_argument('--name')
    parser.add_argument('--decoder-cache')
    known,_=parser.parse_known_args()
    if known.name is None:
        suffix='' if known.dead_training=='metrica' else '_'+known.dead_training
        sys.argv += ['--name',f'submission_{known.variant}{suffix}_strict']
    if known.decoder_cache is None:
        sys.argv += ['--decoder-cache',str(ROOT/f'out/alex/build_{known.variant}_{known.dead_training}_strict.npz')]
    ms.main()


if __name__=='__main__': main()
