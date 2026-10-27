from common import *
gt = gt_codes()
print("labels outside window:", np.unique(gt[:LO]), np.unique(gt[HI:]))
for s,e,l in runs(gt):
    print(f"{l} {s:>6}-{e-1:>6}  {e-s:>5} fr  {(e-s)/25:6.2f}s   t={(s-LO)/25:6.1f}s")
