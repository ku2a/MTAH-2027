"""Q6: how much possession information is in the Smart Tagging, measured on the full match.

1) Reliability of each tag type with a team: share of pseudo-labelled frames (exp-003 hold, ball
   visible, outside the public window +-1 min) inside the tag window whose team equals the tag's
   team, overall and by position inside the window (quintiles). Read-only public-GT column.
2) Coverage: share of play frames (and of ball-missing play frames) inside a team-bearing tag.
3) Transitions: where does the pseudo-label switch to team X inside an ATTACKING TRANSITION(X)
   window? Offsets vs a random-shift baseline.
4) Set pieces / goals: restart team (first clear control after the tag starts) vs tag team.
5) Saves the `tagging` feature family and screens it.
Only aggregates are printed. Needs out/explore/st.pkl (smart_tagging.py).
    uv run python scripts/explore/q6_tagging.py
"""
from featlib import *  # noqa: F403

TEAM_OF = {"Barcelona": H, "Atletic Club": A}
PHASES = ["ATTACKING TRANSITION", "BALL IN FINAL THIRD", "BALL IN THE BOX", "BUILD UP", "CREATING CHANCES",
          "DEFENDING IN ATTACKING THIRD", "DEFENDING IN DEFENSIVE THIRD", "DEFENDING IN MIDDLE THIRD",
          "DEFENSIVE TRANSITION", "LONG BALL", "PLAYERS IN THE BOX", "PROGRESSION"]
SP_TYPES = ["Corner Kick", "Free Kick", "Goal Kick", "Kick Off (After Goal)", "Kick Off (Start)", "Throw-in"]
MEMORY = 60 * FPS  # "time since last tag" features are capped at 60 s

tr = load_tracking()
lab = labels(tr)
N = tr.n_frames
team, play, gt = lab["team"], lab["play"], lab["gt"]
st = pd.read_pickle(os.path.join(OUT, "st.pkl"))
st = st[st.end_frame > st.start_frame].copy()
st["t"] = st.Team.map(TEAM_OF)  # NaN for N/A
pub = np.zeros(N, bool)
pub[LO - MARGIN:HI + MARGIN] = True
ok = play & (team >= 0) & lab["ball"] & ~pub  # same population as featlib `train`
win = np.zeros(N, bool)
win[LO:HI] = True

# ============================================================ 1) reliability per tag type
print("=== 1) tag team == pseudo-label team (frames inside tag windows) ===")
rows = []
for code in PHASES + ["SET PIECES", "GOALS"]:
    sub = st[(st.code == code) & st.t.notna()]
    agree, n_fr, q = [], 0, [[] for _ in range(5)]
    g_agree, g_n = 0, 0
    for _, r in sub.iterrows():
        a, b, t = int(r.start_frame), int(r.end_frame), int(r.t)
        idx = np.arange(a, b)
        m = ok[a:b]
        if m.sum():
            agree.append(np.mean(team[a:b][m] == t))
            n_fr += m.sum()
            pos = ((idx - a) / (b - a) * 5).astype(int)
            for k in range(5):
                mk = m & (pos == k)
                if mk.sum():
                    q[k].append(np.mean(team[a:b][mk] == t))
        gm = win[a:b] & (gt[a:b] < 2)
        g_agree += np.sum(gt[a:b][gm] == t)
        g_n += gm.sum()
    rows.append((code, len(sub), n_fr, np.mean(agree) if agree else np.nan,
                 *[np.mean(x) if x else np.nan for x in q], g_agree / g_n if g_n else np.nan, g_n))
cols = ["code", "n_tags", "n_frames", "agree", "q1", "q2", "q3", "q4", "q5", "gt_agree(ro)", "gt_n"]
print(pd.DataFrame(rows, columns=cols).round(3).to_string(index=False))
print("agree = mean over tags of the share of pseudo-labelled frames whose team == tag team "
      "(< 0.5 means the tag names the team WITHOUT the ball). Base rate P(H) on these frames: "
      f"{np.mean(team[ok] == H):.3f}")

# ============================================================ 2) coverage
print("\n=== 2) coverage of team-bearing phase tags ===")
cov = np.zeros(N, bool)
for _, r in st[st.code.isin(PHASES) & st.t.notna()].iterrows():
    cov[int(r.start_frame):int(r.end_frame)] = True
miss = play & ~lab["ball"]
print(f"play frames covered: {cov[play].mean():.3f}   ball-missing play frames covered: {cov[miss].mean():.3f}")

# ============================================================ 3) transitions: where is the switch?
print("\n=== 3) ATTACKING TRANSITION(X): pseudo-label switch to X, offset from tag start ===")
sw = np.flatnonzero((team[1:] >= 0) & (team[:-1] >= 0) & (team[1:] != team[:-1])) + 1
sw = sw[play[sw]]
sw_to = team[sw]


def offsets(sub, shift=0):
    off, hit = [], 0
    for _, r in sub.iterrows():
        a, b, t = int(r.start_frame) + shift, int(r.end_frame) + shift, int(r.t)
        c = sw[(sw >= a - 10 * FPS) & (sw < b + 10 * FPS) & (sw_to == t)]
        if len(c):
            o = (c - a) / FPS
            off.append(o[np.argmin(np.abs(o))])
            hit += np.any((c >= a) & (c < b))
    return np.array(off), hit


for code in ["ATTACKING TRANSITION", "DEFENSIVE TRANSITION"]:
    sub = st[(st.code == code) & st.t.notna()].copy()
    if code == "DEFENSIVE TRANSITION":
        sub["t"] = 1 - sub.t  # the defending side's opponent gains the ball
    sub = sub[~((sub.start_frame < HI + MARGIN) & (sub.end_frame > LO - MARGIN))]
    off, hit = offsets(sub)
    rng = np.random.default_rng(0)
    base = [offsets(sub, int(rng.integers(2, 6) * 60 * FPS * rng.choice([-1, 1])))[1] for _ in range(20)]
    dur = sub.dur.median()
    print(f"{code:<22} n={len(sub)}  median window {dur:.1f} s  switch to the gaining team inside window: "
          f"{hit}/{len(sub)} (random shift: {np.mean(base):.1f})")
    if len(off):
        print(f"    offset of nearest such switch (s from tag start) p10/p25/p50/p75/p90: "
              f"{np.percentile(off, [10, 25, 50, 75, 90]).round(1)}")

# ============================================================ 4) set pieces and goals
print("\n=== 4) set pieces: first clear control after tag start vs tag team; slow-play share ===")
d = tr.distancia_al_balon()
dmin = np.nanmin(np.where(np.isfinite(d), d, np.inf), 1)
close = np.where(dmin < CTRL_DIST, lab["near_team"], -1)
s = pd.Series(close)
run = s.groupby(s.ne(s.shift()).cumsum()).cumcount().values + 1
first_ctrl = np.where((close >= 0) & (run == CTRL_FRAMES), close, -1)
speed = pd.Series(np.nanmean(tr.velocidad, 1)).rolling(3 * FPS, center=True, min_periods=1).mean().values
slow = speed < 1.0
for typ in SP_TYPES:
    sub = st[(st.code == "SET PIECES") & (st.Type == typ)]
    same, known, slow_share, first_off = 0, 0, [], []
    for _, r in sub.iterrows():
        a, b = int(r.start_frame), int(r.end_frame)
        slow_share.append(slow[a:b].mean())
        c = np.flatnonzero(first_ctrl[a:b + 10 * FPS] >= 0)
        if len(c):
            first_off.append(c[0] / FPS)
            if pd.notna(r.t):
                known += 1
                same += first_ctrl[a + c[0]] == r.t
    tt = f"{same}/{known}" if known else "n/a (no team)"
    print(f"  {typ:<22} n={len(sub):>2}  first control == tag team: {tt:<14} slow share in window "
          f"{np.mean(slow_share):.2f} (play {slow[play].mean():.2f})  first control at p50 {np.median(first_off) if first_off else np.nan:.1f} s")
g = st[(st.code == "GOALS") & st.t.notna()]
before = [team[int(r.start_frame) - 1] == r.t for _, r in g.iterrows()]
print(f"  GOALS (n={len(g)}): pseudo-label team at tag start == tag team in {sum(before)}/{len(g)}; "
      f"median duration {g.dur.median():.0f} s")

# ============================================================ 5) feature family
print("\n=== 5) tagging feature family ===")
cols, names = [], []
for code in PHASES + ["SET PIECES", "GOALS"]:
    sub = st[(st.code == code) & st.t.notna()]
    act = np.zeros(N, np.float32)     # +1 tag team A, -1 tag team H, 0 none
    pos = np.full(N, np.nan, np.float32)
    since = np.full(N, np.nan, np.float32)
    last_sign = np.zeros(N, np.float32)
    starts = np.zeros(N, np.float32)
    for _, r in sub.iterrows():
        a, b = int(r.start_frame), int(r.end_frame)
        sg = 1.0 if r.t == A else -1.0
        act[a:b] = sg
        pos[a:b] = np.linspace(0, 1, b - a, endpoint=False)
        starts[a] = sg
    # time since the start of the last tag of this code (capped) and its sign
    idx = np.where(starts != 0, np.arange(N), -1)
    last = np.maximum.accumulate(idx)
    has = last >= 0
    since[has] = np.minimum(np.arange(N)[has] - last[has], MEMORY) / FPS
    last_sign[has] = starts[last[has]]
    last_sign[has & (since >= MEMORY / FPS)] = 0
    k = code.lower().replace(" ", "_")
    cols += [act, pos, since, last_sign]
    names += [f"{k}_active", f"{k}_pos", f"{k}_since", f"{k}_last_sign"]
for typ in SP_TYPES:
    a_ = np.zeros(N, np.float32)
    for _, r in st[(st.code == "SET PIECES") & (st.Type == typ)].iterrows():
        a_[int(r.start_frame):int(r.end_frame)] = 1
    cols.append(a_)
    names.append("sp_" + typ.lower().replace(" ", "_").replace("(", "").replace(")", ""))
Xt = np.column_stack(cols).astype(np.float32)
Xt[~play] = np.nan
save_family("tagging", Xt, names)
screen(Xt, names, lab, top=20)
print(f"GBM tagging alone:")
gbm_cv(Xt, lab)
