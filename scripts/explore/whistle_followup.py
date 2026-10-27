"""What follows a whistle? (whistle -> D direction, i.e. precision of the whistle as a D cue)

1) Public GT window: for every whistle heard while the ball is alive, does a D start within the
   next N seconds? Compared with the same question asked at random alive instants (chance level).
2) Whole match, no labels: event-triggered averages of player movement after whistles
   (mean speed, share of near-static players, ball visibility), against random instants, and against
   the 4 known D starts of the public window as a reference of what a stoppage looks like.
Run whistle_features.py first.
"""
import sys
import warnings

from common import *  # noqa: F403
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
from whistle_detect import detect  # noqa: E402

tr = atd.load(); gt = gt_codes()
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    speed = np.nanmean(tr.velocidad, 1)                                  # mean player speed
    vis = np.isfinite(tr.velocidad)
    static = np.where(vis.sum(1) > 0, ((tr.velocidad < 1.0) & vis).sum(1) / np.maximum(vis.sum(1), 1), np.nan)
graded = np.zeros(tr.n_frames, bool)
for a, b in HALVES:
    graded[a:b] = True
ev = detect(25)
ev["strong"] = (ev.max_contrast >= 35) & (ev.max_harm >= 20) & (ev.dur_s >= 0.4)
kick = [11185, 113742, 49711, 62100, 75545, 163088]                  # kickoffs: whistle starts play
ev["kickoff"] = ev.frame.apply(lambda f: any(-150 <= k - f <= 100 for k in kick))

# ---------------------------------------------------------------- 1) public window
print("=== 1) public window: whistle while ball alive -> does a D start within N s? ===")
d_starts = [s for s, e, l in runs(gt) if l == "D"]
def next_d(f):
    later = [s for s in d_starts if s >= f]
    return (later[0] - f) / 25 if later else np.inf
alive_w = [f for f in range(LO, HI) if gt[f] in (0, 1)]
pub = ev[(ev.frame >= LO) & (ev.frame < HI)].copy()
pub = pub[pub.frame.apply(lambda f: gt[f] in (0, 1)) & ~pub.kickoff]
pub["next_D_s"] = pub.frame.apply(next_d)
for _, e in pub.iterrows():
    print("  frame %6d  contrast %4.1f  dur %.2fs  harm %4.1f  %-6s -> next D starts in %5.1f s" % (
        e.frame, e.max_contrast, e.dur_s, e.max_harm, "STRONG" if e.strong else "", e.next_D_s))
nd = np.array([next_d(f) for f in alive_w])
for N in (3, 5, 10):
    print("  D within %2d s: whistles %d/%d = %.2f  | strong %d/%d | chance (random alive frame) %.2f" % (
        N, (pub.next_D_s <= N).sum(), len(pub), (pub.next_D_s <= N).mean(),
        (pub[pub.strong].next_D_s <= N).sum(), pub.strong.sum(), np.mean(nd <= N)))

# ---------------------------------------------------------------- 2) whole match
print("\n=== 2) whole match: what do players do after a whistle? (event-triggered medians) ===")
OFFS = [-10, -5, -2, 0, 2, 4, 6, 8, 10, 15, 20, 30]
def profile(frames, sig):
    rows = []
    for f in frames:
        if f - 260 < 0 or f + 760 >= tr.n_frames:
            continue
        rows.append([np.nanmean(sig[f + int(o * 25) - 12:f + int(o * 25) + 13]) for o in OFFS])
    return np.array(rows)
rng = np.random.RandomState(0)
rand = rng.choice(np.flatnonzero(graded), 3000, replace=False)
groups = {
    "random instants": rand,
    "GT D starts (public, n=4)": np.array(d_starts),
    "whistles strong (no KO)": ev[graded[ev.frame] & ev.strong & ~ev.kickoff].frame.values,
    "whistles weak (no KO)": ev[graded[ev.frame] & ~ev.strong & ~ev.kickoff].frame.values,
    "  weak, contrast>=30": ev[graded[ev.frame] & ~ev.strong & ~ev.kickoff & (ev.max_contrast >= 30)].frame.values,
    "  weak, contrast<30": ev[graded[ev.frame] & ~ev.strong & ~ev.kickoff & (ev.max_contrast < 30)].frame.values,
}
# whistles heard while the tracker has lost the ball (no ball in [-1, +1] s)
nb = np.array([not tr.balon_visible[f - 25:f + 26].any() for f in ev.frame])
groups["strong, ball NOT seen +-1s"] = ev[graded[ev.frame] & ev.strong & ~ev.kickoff & nb].frame.values
groups["strong, ball seen +-1s"] = ev[graded[ev.frame] & ev.strong & ~ev.kickoff & ~nb].frame.values
groups["weak, ball NOT seen +-1s"] = ev[graded[ev.frame] & ~ev.strong & ~ev.kickoff & nb].frame.values
for name, sig in (("mean player speed (m/s)", speed), ("share of players < 1 m/s", static),
                  ("ball visible (mean)", tr.balon_visible.astype(float))):
    print("\n  %s   offsets (s): %s" % (name, " ".join("%5d" % o for o in OFFS)))
    for g, frames in groups.items():
        p = profile(frames, sig)
        agg = np.nanmean(p, 0) if name.startswith("ball visible") else np.nanmedian(p, 0)
        print("    %-28s n=%4d  %s" % (g, len(p), " ".join("%5.2f" % v for v in agg)))

# per-event: does the play stop? drop = speed[+4..+12 s] / speed[-6..-1 s]
def drop(frames):
    out = []
    for f in frames:
        if f - 150 < 0 or f + 300 >= tr.n_frames:
            continue
        b, a = np.nanmean(speed[f - 150:f - 25]), np.nanmean(speed[f + 100:f + 300])
        out.append(a / b if b > 0 else np.nan)
    return np.array(out)
print("\n  speed ratio after/before  (after = +4..+12 s, before = -6..-1 s):  P(ratio<0.6)  P(ratio<0.75)  median")
for g, frames in groups.items():
    r = drop(frames)
    print("    %-28s n=%4d   %.2f   %.2f   %.2f" % (g, len(r), np.nanmean(r < 0.6), np.nanmean(r < 0.75), np.nanmedian(r)))
