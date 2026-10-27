import sys; sys.path.insert(0, "/home/kura/Pablo/ML/MTAH-2027/scripts/explore")
from hmmlib import *
ctx = Ctx(); b = np.load(os.path.join(OUT, "fe_combine_oof.npz"))
gt = ctx.gt; w = slice(LO, HI); g = gt[w]
def f1s(p):
    p = p[w]; out = []
    for k in (0, 1, 2):
        tp = np.sum((p == k) & (g == k)); fp = np.sum((p == k) & (g != k)); fn = np.sum((p != k) & (g == k))
        out.append((2*tp/(2*tp+fp+fn), tp/max(tp+fp,1), tp/max(tp+fn,1)))
    return np.array(out)
masks = ctx.masks()
for name, fn in [("(e) exp-013", lambda v: ctx.decode(v, b["P_both"], b["P_free"])),
                 ("(f) + Q10 D", lambda v: ctx.decode(v, b["P_both"], b["P_free"], q10=True))]:
    r = np.array([f1s(fn(v)) for v in masks[1:]]).mean(0)
    p = fn(masks[1])
    print(f"{name}: F1 H {r[0,0]:.3f} (P {r[0,1]:.2f} R {r[0,2]:.2f}) | A {r[1,0]:.3f} (P {r[1,1]:.2f} R {r[1,2]:.2f}) | D {r[2,0]:.3f} (P {r[2,1]:.2f} R {r[2,2]:.2f})")
# D rule alone vs GT on the window (ball-independent)
slow = ctx.F.slow[w]
print(f"GT D share in window {np.mean(g==2):.3f}; speed-rule D share {slow.mean():.3f}; "
      f"GT D frames flagged slow {np.mean(slow[g==2]):.3f}; slow frames that are GT D {np.mean(g[slow]==2):.3f}")
# what if D were perfect / team perfect, with (e)
v = masks[1:]
pe = [ctx.decode(m, b["P_both"], b["P_free"]) for m in v]
oD = [np.where(gt == 2, 2, np.where(p == 2, np.where(np.roll(p,0)==2, p, p), p)) for p in pe]
def team_only(p):  # replace D by GT D; frames we called D but GT alive -> keep previous team
    q = p.copy(); q[w][:] = q[w]
    seg = q[w].copy(); seg[seg == 2] = 3; seg[g == 2] = 2
    q[w] = seg; return q
mac = np.mean([pm.evaluate(gt, team_only(p))["macro_f1"] for p in pe]); sp = np.mean([pm.evaluate(gt, team_only(p))["spell_f1_mean"] for p in pe])
print(f"(e) with GT D (our team, X on our false D): macroF1 {mac:.3f} spellF1 {sp:.3f}")
