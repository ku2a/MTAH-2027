"""RV9 (TR9): minimum-Bayes-risk decoding for spellF1 on the joint H/A/D HMM of hmm3.viterbi3.

Viterbi returns the single most probable path; spellF1 rewards getting possessions (maximal H / A
runs) right. MBR draws K paths from the HMM posterior (forward filtering, backward sampling) and
returns, among those samples and the Viterbi path, the one with the highest mean spellF1 against
the samples (the expected spellF1 if the posterior were the truth).

Same model as viterbi3: states H, A, D_1..D_m (D_m loops); same emissions and transitions, so with
K -> 0 it reduces to Viterbi. Codes 0=H, 1=A, 2=D.
"""
import numpy as np

from hmm3 import FPS, _loglik

H, A, D = 0, 1, 2
IOUS = (0.3, 0.4, 0.5, 0.6, 0.7)


def _model(p_team, p_dead, prior_t, prior_d, temp_t, temp_d, poss_per_min, stops_per_min, min_dead_s,
           mean_dead_s, bias, force_dead):
    la, lh = _loglik(p_team, prior_t, temp_t)
    ld, ll = _loglik(p_dead, prior_d, temp_d, bias)
    if force_dead is not None:
        ld = np.where(force_dead, 0.0, ld)
        ll = np.where(force_dead, -50.0, ll)
    eh, ea = lh + ll, la + ll
    ld = ld + np.maximum(la, lh)
    m = max(int(min_dead_s * FPS), 1)
    p_sw = poss_per_min / 60 / FPS
    p_stop = stops_per_min / 60 / FPS
    p_end = 1.0 / max((mean_dead_s - min_dead_s) * FPS, 1.0)
    tr = dict(stay=np.log(1 - p_sw - p_stop), sw=np.log(p_sw), stop=np.log(p_stop), end=np.log(p_end / 2),
              dstay=np.log(1 - p_end))
    return eh, ea, ld, m, tr


def forward(eh, ea, ld, m, t):
    """Log forward messages: aH, aA (n,), aD (n, m)."""
    n = len(eh)
    aH, aA = np.empty(n), np.empty(n)
    aD = np.full((n, m), -np.inf)
    aH[0], aA[0] = eh[0], ea[0]
    aD[0, 0] = ld[0] + t["stop"]
    lae = np.logaddexp
    for i in range(1, n):
        h, a, d = aH[i - 1], aA[i - 1], aD[i - 1]
        dm = d[-1] + t["end"]
        aH[i] = lae(lae(h + t["stay"], a + t["sw"]), dm) + eh[i]
        aA[i] = lae(lae(a + t["stay"], h + t["sw"]), dm) + ea[i]
        new = np.empty(m)
        new[0] = lae(h, a) + t["stop"]
        if m > 1:
            new[1:] = d[:-1]
            new[-1] = lae(d[-2], d[-1] + t["dstay"])
        else:
            new[0] = lae(new[0], d[0] + t["dstay"])
        aD[i] = new + ld[i]
    return aH, aA, aD


def sample_paths(aH, aA, aD, m, t, k, rng):
    """Backward sampling of k paths. State index: 0=H, 1=A, 2+j = D_{j+1}. Returns (k, n) codes."""
    n = len(aH)
    out = np.empty((k, n), np.int8)
    last = np.concatenate([[aH[-1], aA[-1]], aD[-1]])
    s = _draw(np.tile(last, (k, 1)), rng)
    out[:, -1] = np.minimum(s, 2)
    dm = 2 + m - 1
    for i in range(n - 1, 0, -1):
        h, a, d = aH[i - 1], aA[i - 1], aD[i - 1]
        new = s.copy()
        # predecessors of H / A: same team (stay), other team (sw), D_m (end)
        for team, other in ((0, 1), (1, 0)):
            idx = np.flatnonzero(s == team)
            if len(idx):
                own, oth = (h, a) if team == 0 else (a, h)
                lp = np.array([own + t["stay"], oth + t["sw"], d[-1] + t["end"]])
                c = _draw(np.tile(lp, (len(idx), 1)), rng)
                new[idx] = np.where(c == 0, team, np.where(c == 1, other, dm))
        # predecessor of D_1: H or A (stop)
        idx = np.flatnonzero(s == 2)
        if len(idx):
            c = _draw(np.tile(np.array([h, a]), (len(idx), 1)), rng)
            new[idx] = c
        if m > 1:
            mid = (s > 2) & (s < dm)
            new[mid] = s[mid] - 1  # D_j <- D_{j-1}
            idx = np.flatnonzero(s == dm)
            if len(idx):
                c = _draw(np.tile(np.array([d[-2], d[-1] + t["dstay"]]), (len(idx), 1)), rng)
                new[idx] = np.where(c == 0, dm - 1, dm)
        s = new
        out[:, i - 1] = np.minimum(s, 2)
    return out


def _draw(logp, rng):
    p = np.exp(logp - logp.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    u = rng.random((len(p), 1))
    return (p.cumsum(1) < u).sum(1)


def spells(codes):
    """Maximal H / A runs as (start, stop, code) arrays."""
    c = np.asarray(codes)
    edge = np.flatnonzero(np.diff(c)) + 1
    st = np.concatenate([[0], edge])
    en = np.concatenate([edge, [len(c)]])
    lab = c[st]
    k = lab < 2
    return st[k], en[k], lab[k]


def spell_f1_fast(gt, pred):
    """spellF1 (mean over IoU 0.3..0.7, greedy one-to-one by IoU, same team) of two code arrays with
    no X (equals possession_metrics.spell_scores on a single run)."""
    gs, ge, gl = gt
    ps, pe, pl = pred
    if len(gs) == 0 or len(ps) == 0:
        return 0.0
    j0 = np.searchsorted(pe, gs, side="right")
    pairs = []
    for i in range(len(gs)):
        j = j0[i]
        while j < len(ps) and ps[j] < ge[i]:
            if pl[j] == gl[i]:
                inter = min(ge[i], pe[j]) - max(gs[i], ps[j])
                if inter > 0:
                    pairs.append((inter / (max(ge[i], pe[j]) - min(gs[i], ps[j])), i, j))
            j += 1
    pairs.sort(reverse=True)
    f1s = []
    for thr in IOUS:
        ug, up, tp = set(), set(), 0
        for iou, i, j in pairs:
            if iou < thr:
                break
            if i in ug or j in up:
                continue
            ug.add(i)
            up.add(j)
            tp += 1
        f1s.append(2 * tp / (len(gs) + len(ps)))
    return float(np.mean(f1s))


def mbr_decode(p_team, p_dead, prior_t, prior_d, *, temp_t, temp_d, poss_per_min=3.0, stops_per_min=1.0,
               min_dead_s=3.0, mean_dead_s=15.0, bias=0.0, force_dead=None, k=64, seed=0, viterbi_path=None,
               return_info=False):
    eh, ea, ld, m, t = _model(p_team, p_dead, prior_t, prior_d, temp_t, temp_d, poss_per_min, stops_per_min,
                              min_dead_s, mean_dead_s, bias, force_dead)
    aH, aA, aD = forward(eh, ea, ld, m, t)
    samples = sample_paths(aH, aA, aD, m, t, k, np.random.default_rng(seed))
    cands = list(samples) + ([viterbi_path] if viterbi_path is not None else [])
    sp_s = [spells(s) for s in samples]
    sp_c = [spells(c) for c in cands]
    score = np.array([np.mean([spell_f1_fast(g, c) for g in sp_s]) for c in sp_c])
    best = int(np.argmax(score))
    if return_info:
        return cands[best], dict(score=score, best=best, n_spells=[len(s[0]) for s in sp_c])
    return cands[best]
