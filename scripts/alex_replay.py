"""Replay saved decoder inputs and verify the resulting submission checksum."""
import argparse
import hashlib
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--expect-sha256')
    args=ap.parse_args()
    cache,output=args.cache.resolve(),args.output.resolve()
    sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/explore'),str(ROOT/'src')]
    import numpy as np
    import make_submission as ms
    with np.load(cache,allow_pickle=False) as z:
        m={k:z[k] for k in z.files}
    m['temp'],m['prior']=float(m['temp']),float(m['prior'])
    m['periods']=[tuple(map(int,p)) for p in m['periods']]
    pred=ms.decode(m,m['bv'])
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='\n') as handle:
        handle.write('frame,label\n')
        handle.writelines(f'{i},{ms.LABELS[c]}\n' for i,c in enumerate(pred))
    sha=hashlib.sha256(output.read_bytes()).hexdigest()
    if args.expect_sha256 and sha!=args.expect_sha256:
        raise RuntimeError('Replay checksum differs from the frozen submission')
    print(f'Replayed {len(pred)} rows; sha256 {sha}')


if __name__=='__main__': main()
