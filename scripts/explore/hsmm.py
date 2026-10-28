"""Joint H / A / D hidden semi-Markov decoder (T2, idea taken from olivers-branch duration_decode.py).

Same per-frame emissions as hmm3.viterbi3 (temperature-scaled log-likelihood ratios of P(A) and P(dead),
D also taking the better team emission), but every segment pays an explicit duration log-probability
instead of the geometric duration implied by a per-frame self-transition, plus a learned log-probability
for the state change between consecutive segments (H<->A, H/A -> D, D -> H/A; no H -> H).

Segments start and end on a grid of `grid` frames (0.2 s by default) so the dynamic programme stays cheap.
Duration priors come from labelled OTHER matches (Metrica event-derived codes), never from BAR-ATH.
Returns codes 0=H, 1=A, 2=D.
"""
import numpy as np
from scipy.stats import norm

from hmm3 import _loglik

H, A, D = 0, 1, 2
FPS = 25


def runs(codes, valid):
    """(state, length) of the maximal runs of H/A/D inside `valid` (runs touching X are dropped)."""
    out = []
    edges = np.flatnonzero(np.diff(np.r_[-1, np.where(valid, codes, 9), -1]))
    for a, b in zip(edges[:-1], edges[1:]):
        if valid[a] and codes[a] < 3:
            out.append((int(codes[a]), b - a))
    return out


def fit_prior(code_list, valid_list, *, grid=5, kind="lognormal", max_team_s=120.0, max_dead_s=400.0,
              bandwidth=0.25):
    """Duration log-pmfs over grid steps for (team, dead) and the segment transition log-matrix.

    H and A share one duration distribution (no home bias). kind = "lognormal" (fit on log lengths,
    as in olivers-branch) or "empirical" (Gaussian KDE of the log lengths)."""
    seq = [runs(c, v) for c, v in zip(code_list, valid_list)]
    team = np.array([n for s in seq for st, n in s if st < 2], float)
    dead = np.array([n for s in seq for st, n in s if st == 2], float)
    pmfs = []
    for x, max_s in ((team, max_team_s), (dead, max_dead_s)):
        k = np.arange(1, int(max_s * FPS / grid) + 1)
        hi, lo = np.log(k * grid), np.log(np.maximum((k - 1) * grid, 1e-9))
        lx = np.log(x)
        if kind == "lognormal":
            mu, sd = lx.mean(), lx.std()
            p = norm.cdf((hi - mu) / sd) - norm.cdf((lo - mu) / sd)
        else:
            p = np.mean(norm.cdf((hi[:, None] - lx) / bandwidth) - norm.cdf((lo[:, None] - lx) / bandwidth), 1)
        p = np.maximum(p, 1e-12)
        pmfs.append(np.log(p / p.sum()))
    # segment transitions, H and A pooled symmetrically
    cnt = np.zeros((3, 3))
    for s in seq:
        for (a, _), (b, _) in zip(s[:-1], s[1:]):
            cnt[a, b] += 1
    to_other = cnt[0, 1] + cnt[1, 0]
    to_dead = cnt[0, 2] + cnt[1, 2]
    p_sw = to_other / (to_other + to_dead)
    T = np.full((3, 3), -np.inf)
    T[H, A] = T[A, H] = np.log(p_sw)
    T[H, D] = T[A, D] = np.log(1 - p_sw)
    T[D, H] = T[D, A] = np.log(0.5)
    stats = dict(team_median_s=np.median(team) / FPS, dead_median_s=np.median(dead) / FPS,
                 n_team=len(team), n_dead=len(dead), p_switch=p_sw)
    return dict(dur=[pmfs[0], pmfs[0], pmfs[1]], T=T, grid=grid, stats=stats)


def hsmm3(p_team, p_dead, prior_t, prior_d, prior, *, temp_t, temp_d, bias=0.0, w=1.0, force_dead=None,
          **_ignored):
    n = len(p_dead)
    la, lh = _loglik(p_team, prior_t, temp_t)
    ld, ll = _loglik(p_dead, prior_d, temp_d, bias)
    if force_dead is not None:
        ld = np.where(force_dead, 0.0, ld)
        ll = np.where(force_dead, -50.0, ll)
    em = np.stack([lh + ll, la + ll, ld + np.maximum(la, lh)], 1)
    G = prior["grid"]
    edges = np.r_[np.arange(0, n, G), n]
    E = np.vstack([np.zeros(3), np.cumsum(em, 0)])[edges]  # (m, 3) cumulative emission at each edge
    m = len(edges)
    dur = [w * d for d in prior["dur"]]
    T = prior["T"]
    alpha = np.full((m, 3), -np.inf)
    best_in = np.full((m, 3), -np.inf)   # best score entering state s at edge j
    from_s = np.zeros((m, 3), np.int8)
    back = np.zeros((m, 3), np.int32)
    best_in[0] = np.log(1 / 3)
    for i in range(1, m):
        for s in range(3):
            K = len(dur[s])
            j = np.arange(max(0, i - K), i)
            k = np.minimum(np.ceil((edges[i] - edges[j]) / G).astype(int), K)
            cand = best_in[j, s] - E[j, s] + dur[s][k - 1]
            b = int(np.argmax(cand))
            alpha[i, s] = cand[b] + E[i, s]
            back[i, s] = j[b]
        for s in range(3):
            c = alpha[i] + T[:, s]
            c[s] = -np.inf
            f = int(np.argmax(c))
            best_in[i, s], from_s[i, s] = c[f], f
    out = np.zeros(n, np.int8)
    i, s = m - 1, int(np.argmax(alpha[-1]))
    while i > 0:
        j = back[i, s]
        out[edges[j]:edges[i]] = s
        s, i = int(from_s[j, s]), j
    return out
