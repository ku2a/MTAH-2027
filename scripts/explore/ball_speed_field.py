from common import *
import re
tr = atd.load(); gt = gt_codes()
bs = tr.balon_velocidad; f = np.isfinite(bs)
print("unique count", len(np.unique(bs[f])), "sample", np.unique(bs[f])[:10])
# runs of presence
d = np.diff(np.r_[0, f.astype(int), 0]); st = np.flatnonzero(d==1); en = np.flatnonzero(d==-1)
L = en-st
print("presence runs:", len(L), "len pct", np.percentile(L,[5,25,50,75,95,100]))
# relation to ball visibility
bv = tr.balon_visible
print("P(ball pos visible | speed present) = %.3f"%bv[f].mean())
# inside public window
w = slice(LO,HI)
print("present in public window frames:", f[w].sum())
for k,n in [(0,"H"),(1,"A"),(2,"D")]:
    print(n, f[w][gt[w]==k].mean())
# by halves / time
for a,b,name in [(0,11185,"pre"),(11185,90652,"1H"),(90652,110808,"HT"),(110808,190198,"2H"),(190198,199319,"post")]:
    print(name, "speed present %.3f  ball vis %.3f  players vis %.1f"%(f[a:b].mean(), bv[a:b].mean(), tr.visible[a:b].sum(1).mean()))
# raw text: look at lines where speed present but pos NaN
raw = os.path.join(atd.source_dir("tactical"), "BAR-ATH_tactical_atd.txt")
idx = np.flatnonzero(f & ~bv)[:3]
with open(raw) as h:
    for i,line in enumerate(h):
        if i in idx: print(i, line.rstrip().rsplit(":",1)[1])
        if i>idx.max(): break
