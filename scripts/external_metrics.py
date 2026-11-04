"""Episode diagnostics that never match events across period boundaries."""
import numpy as np
from hmm3 import episode_scores


def dead_episodes_by_period(truth, prediction, valid, periods):
    """Insert unscored separators without dropping any frame from either period."""
    ts, ps, vs = [], [], []
    for a, b in periods:
        ts.extend((truth[a:b], np.array([False])))
        ps.extend((prediction[a:b], np.array([False])))
        vs.extend((valid[a:b], np.array([False])))
    return episode_scores(np.concatenate(ts), np.concatenate(ps), valid=np.concatenate(vs))
