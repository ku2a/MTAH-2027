"""Build a protocol-corrected Kura reference without reading public labels.

Run from any directory: uv run python scripts/alex_pipeline.py --variant v7b
External datasets must first be downloaded with download_metrica.py / download_dfl.py.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--variant', choices=('v4', 'v6', 'v7', 'v7b'), default='v4')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--dead-training', choices=('metrica', 'external-metrica', 'mixed'), default='metrica')
    args = ap.parse_args()
    os.chdir(ROOT)
    os.environ['OMP_NUM_THREADS'] = str(args.threads)
    os.environ['MTAH_ALLOW_PUBLIC_GT'] = '0'
    sys.path[:0] = [str(ROOT/'scripts/explore'), str(ROOT/'src')]
    import numpy as np
    import featlib
    from exp026_metrica_features import free_families, ball_families
    logdir = ROOT/'out/alex'
    logdir.mkdir(parents=True, exist_ok=True)
    for script, output in [('audio_extract.py', ROOT/'out/audio/tactical_22k.npy'),
                           ('whistle_features.py', ROOT/'out/audio/whistle_feats.npz')]:
        if not output.exists():
            with (logdir/(script+'.log')).open('w') as f:
                subprocess.run([sys.executable, str(ROOT/'scripts/explore'/script)],
                               cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
    tr = featlib.load_tracking()
    if args.variant in ('v7', 'v7b'):
        import fe_geometry as fg
        team, ok = fg.prepare(tr)
        n = tr.n_frames
        sub = fg.sub_features(team, ok, n)
        fs = [('goalside', fg.fam_goalside(team, ok, n)),
              ('shape', fg.fam_shape(team, ok, n, sub)),
              ('convergence', fg.fam_convergence(team, ok, n)),
              ('graph_intra', fg.fam_graph(team, ok, n, sub)),
              ('space', fg.fam_space(sub, ok))]
        for name, (X, names) in fs:
            featlib.save_family(name, X, names)
        del fs, team, sub
    else:
        for script in ('fe_geometry.py', 'fe_temporal.py'):
            print('Preparing', script, flush=True)
            with (logdir/(script+'.log')).open('w') as f:
                subprocess.run([sys.executable, str(ROOT/'scripts/explore'/script)],
                               cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
    # Execute only the feature computation, excluding exploratory scoring/harness code.
    src = (ROOT/'scripts/explore/fb_ball.py').read_text()
    ns = {'__name__': 'alex_ball_features', '__file__': str(ROOT/'scripts/explore/fb_ball.py')}
    exec(compile(src[:src.index('if "--cached" in sys.argv')], ns['__file__'], 'exec'), ns)
    for name, (X, names) in ns['compute_families']().items():
        featlib.save_family(name, X, names)
    print('Features ready; building frozen', args.variant, flush=True)
    cmd = [sys.executable, str(ROOT/'scripts/alex_strict_submission.py'), '--variant', args.variant,
           '--dead-training', args.dead_training, '--decoder-cache',
           str(ROOT/f'out/alex/build_{args.variant}_{args.dead_training}_strict.npz')]
    subprocess.run(cmd, cwd=ROOT, check=True)
    name = f'submission_{args.variant}' + ('_' + args.dead_training if args.dead_training != 'metrica' else '')
    subprocess.run([sys.executable, str(ROOT/'docs/more-than-a-hack-2027/evaluation/validate_submission.py'),
                    str(ROOT/f'out/submission/{name}_strict.csv')], cwd=ROOT, check=True)
    print('Schema validation complete. Public labels were not read.', flush=True)


if __name__ == '__main__':
    main()
