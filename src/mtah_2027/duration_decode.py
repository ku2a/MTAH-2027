"""Semi-Markov decoding: external-data duration priors, not target spell counts."""
import numpy as np
from scipy.ndimage import maximum_filter1d

from mtah_2027.possession_models import decode


def duration_prior(games):
    samples = [[], [], []]
    for game in games:
        y = game["y"]
        periods = game["periods"]
        changes = np.r_[True, (y[1:] != y[:-1]) | (periods[1:] != periods[:-1]), True]
        edges = np.flatnonzero(changes)
        for a, b in zip(edges[:-1], edges[1:]):
            if y[a] < 3:
                samples[int(y[a])].append(b-a)
    # H and A share a distribution: no home-team duration bias.
    team = samples[0] + samples[1]
    result = []
    for values in (team, team, samples[2]):
        values = np.asarray(values, float)
        logs = np.log(np.maximum(values, 1))
        result.append({"mu": float(np.mean(logs)), "sigma": float(max(.75, np.std(logs))),
                       "max_samples": int(max(600, np.max(values)*1.5)), "segments": len(values)})
    return result


def semimarkov(probability, periods, penalty, duration_weight, prior, boundary=None):
    if duration_weight == 0:
        return decode(probability, periods, penalty, boundary)
    prediction = np.full(len(probability), 3, np.int8)
    period_edges = np.flatnonzero(np.diff(np.r_[-1, periods, -1]))
    for begin, end in zip(period_edges[:-1], period_edges[1:]):
        if periods[begin] == 0:
            continue
        p = probability[begin:end]
        n = len(p)
        labels = p.argmax(1)
        changes = np.flatnonzero(labels[1:] != labels[:-1]) + 1
        local_boundary = np.zeros(n) if boundary is None else boundary[begin:end]
        peaks = np.flatnonzero((local_boundary == maximum_filter1d(local_boundary, 5)) & (local_boundary > .35))
        # One-second grid plus all network changes/peaks: precise where evidence exists.
        edges = np.unique(np.r_[0, n, np.arange(0, n, 5), changes, peaks]).astype(int)
        prefix = np.vstack([np.zeros(3), np.cumsum(-np.log(np.clip(p, 1e-6, 1)), axis=0)])
        dp = np.full((len(edges), 3), np.inf)
        other = np.full_like(dp, np.inf)
        other_state = np.zeros((len(edges), 3), np.int8)
        previous = np.zeros((len(edges), 3), np.int32)
        previous_state = np.zeros((len(edges), 3), np.int8)
        dp[0] = 0
        other[0] = 0
        duration_cost = []
        for distribution in prior:
            lengths = np.arange(1, distribution["max_samples"]+1)
            logs = np.log(lengths)
            cost = .5*((logs-distribution["mu"])/distribution["sigma"])**2 + logs
            cost -= cost.min()
            duration_cost.append(np.r_[np.inf, cost])
        for i in range(1, len(edges)):
            t = edges[i]
            for state in range(3):
                left = np.searchsorted(edges, t-prior[state]["max_samples"])
                candidates = np.arange(left, i)
                lengths = t-edges[candidates]
                switching = penalty*(1-.8*local_boundary[np.minimum(edges[candidates], n-1)])
                switching[edges[candidates] == 0] = 0
                score = (other[candidates, state] + switching
                    + prefix[t, state]-prefix[edges[candidates], state]
                    + duration_weight*duration_cost[state][lengths])
                chosen = int(candidates[np.argmin(score)])
                dp[i, state] = score.min()
                previous[i, state] = chosen
                previous_state[i, state] = other_state[chosen, state]
            for state in range(3):
                best = int(np.argmin(np.where(np.arange(3) == state, np.inf, dp[i])))
                other[i, state] = dp[i, best]
                other_state[i, state] = best
        index, state = len(edges)-1, int(dp[-1].argmin())
        while index:
            prev = previous[index, state]
            prediction[begin+edges[prev]:begin+edges[index]] = state
            state = int(previous_state[index, state])
            index = int(prev)
    return prediction
