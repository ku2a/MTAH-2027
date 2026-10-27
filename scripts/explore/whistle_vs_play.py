"""Do detected whistles line up with stoppages?

1) Public GT window: whistles vs the start/end of each D segment.
2) Whole match (no labels): mean player speed before vs after each whistle, compared with random
   instants; and what the Smart Tagging set pieces / kickoffs look like around them.
Run whistle_features.py first.
"""
import sys

from common import *  # noqa: F403  (chdir to out/explore)
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
from whistle_detect import detect  # noqa: E402

tr = atd.load(); gt = gt_codes()
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    spd = np.nanmean(tr.velocidad, 1)
spd_s = pd.Series(spd).rolling(25, center=True, min_periods=1).mean().values
graded = np.zeros(tr.n_frames, bool)
for a, b in HALVES:
    graded[a:b] = True

SLOW = 1.0  # m/s, 1 s smoothed mean player speed; D frames have median 1.2 in the public window


def after_before(frames, pre=(-125, 0), post=(25, 250)):
    """(speed before, speed after, fraction of 'slow' frames after) per instant."""
    out = []
    for f in frames:
        if f + post[1] >= tr.n_frames or f + pre[0] < 0:
            continue
        b, a = spd_s[f + pre[0]:f + pre[1]], spd_s[f + post[0]:f + post[1]]
        if np.isfinite(b).sum() < 10 or np.isfinite(a).sum() < 10:
            continue
        out.append((np.nanmean(b), np.nanmean(a), np.nanmean(a < SLOW)))
    return np.array(out)


def summary(name, x):
    print("%-28s n=%4d  speed before %.2f after %.2f | P(after<0.75*before) %.2f | mean slow-frac in +1..+10s %.2f | P(slow-frac>0.5) %.2f" % (
        name, len(x), np.median(x[:, 0]), np.median(x[:, 1]), np.mean(x[:, 1] < 0.75 * x[:, 0]),
        x[:, 2].mean(), np.mean(x[:, 2] > 0.5)))

rng = np.random.RandomState(0)
rand = rng.choice(np.flatnonzero(graded), 2000, replace=False)
summary("random graded instants", after_before(rand))

for thr in (25, 30, 35):
    ev = detect(thr)
    ev = ev[ev.frame.apply(lambda f: graded[f])]
    summary("whistles >%d dB" % thr, after_before(ev.frame.values))
    for lo_, hi_ in ((25, 30), (30, 35), (35, 99)):
        sub = ev[(ev.max_contrast > lo_) & (ev.max_contrast <= hi_)]
        if thr == 25 and len(sub):
            summary("   contrast in (%d,%d]" % (lo_, hi_), after_before(sub.frame.values))

print("\n--- public GT window ---")
ev = detect(25)
w = ev[(ev.frame >= LO - 100) & (ev.frame < HI)]
segs = runs(gt)
for _, e in w.iterrows():
    f = int(e.frame)
    lab = "HADX"[gt[f]] if LO <= f < HI else "-"
    nxt = "HADX"[gt[min(HI - 1, f + 75)]] if LO <= f < HI else "-"
    near = min(segs, key=lambda s: min(abs(s[0] - f), abs(s[1] - f)))
    print("whistle frame %6d  dur %.2fs  contrast %4.1f  GT now %s, +3s %s   nearest boundary: %s %d-%d (start %+.1fs, end %+.1fs)" % (
        f, e.dur_s, e.max_contrast, lab, nxt, near[2], near[0], near[1] - 1, (f - near[0]) / 25, (f - near[1]) / 25))
print("\nD segments in window:", [(s, e - 1) for s, e, l in segs if l == "D"])

print("\n--- 'strong' whistle criterion (from the kickoff / D-related examples) ---")
ev = detect(25)
strong = ev[(ev.max_contrast >= 35) & (ev.max_harm >= 20) & (ev.dur_s >= 0.4)]
weak = ev.drop(strong.index)
for name, sub in (("strong", strong), ("weak (rest)", weak)):
    gsub = sub[sub.frame.apply(lambda f: graded[f])]
    ht = ((sub.frame >= 90652) & (sub.frame < 110808)).sum()
    print("%-12s graded n=%d, halftime n=%d" % (name, len(gsub), ht))
    summary("  " + name, after_before(gsub.frame.values))
# smart tagging set pieces near strong whistles
st = pd.read_pickle("st.pkl")
sp = st[st.code == "SET PIECES"]
gs = strong[strong.frame.apply(lambda f: graded[f])]
hit = []
for f in gs.frame:
    m = sp[(sp.start_frame - 250 <= f) & (f <= sp.end_frame)]
    hit.append(m.Type.iloc[0] if len(m) else "none")
print("strong graded whistles vs Smart Tagging SET PIECES window:", pd.Series(hit).value_counts().to_dict())
for typ in sp.Type.unique():
    s_ = sp[sp.Type == typ]
    n_w = sum(((gs.frame >= a - 250) & (gs.frame <= b)).any() for a, b in zip(s_.start_frame, s_.end_frame))
    print("   %-22s %2d tagged, %2d with a strong whistle in [start-10s, end]" % (typ, len(s_), n_w))
