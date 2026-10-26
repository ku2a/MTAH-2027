"""HMM baseline: the reference baseline's evidence, decoded with Viterbi instead of a vote window.

Lives in scripts/ of the team repo, but runs from the root of a clone of
metrica-sports/more-than-a-hack-2027 (it imports games.py and starter/baseline.py from there).
Copy it next to games.py and run:

    python hmm_baseline_v2.py                # emit weight 0.2 -> evaluation/results/hmm_baseline_w0.2.csv
    python evaluation/validate_submission.py evaluation/results/hmm_baseline_w0.2.csv
    python evaluation/run_evaluation.py      # scores it next to the four baselines

Other options:

    python hmm_baseline_v2.py --emit-weight 1 0.3 0.2 0.1 0.05   # one CSV per weight
    python hmm_baseline_v2.py --no-speed-cue --name sin_velocidad  # ablation of a dead-ball cue
    python hmm_baseline_v2.py --no-out-cue --name sin_fuera

Results with the default weight 0.2 (2026-10-26):
  public 5 min  spellF1 0.509 (baseline_smooth125 0.424), macroF1 0.758
  full match    ~148 possessions per half, mean ~12 s
  main weakness dead balls are detected late, both at their start and at their end

numpy only, like the scorer. It streams the raw ATD once (a minute or two).

What changes compared with starter/baseline.py
------------------------------------------------
The baseline says "D" whenever the ball is not tracked (41% of graded frames) and then smooths
with a majority vote. Both choices fragment possessions: every lost ball becomes a stoppage, and
the vote window trades flicker against late transitions.

Here every graded frame is explained by a hidden state in {H, A, D} and Viterbi picks the most
likely sequence for each half:

* Transitions cost something, so a single noisy frame cannot switch possession. The cost is set
  from expected spell lengths (seconds), not tuned frame by frame.
* A frame without the ball is NOT evidence of a dead ball. It is (almost) uninformative, so the
  current state simply carries through the gap -- possession kept through occlusions.
* Dead-ball evidence comes from two cheap cues instead: the ball outside the pitch lines, and
  the whole set of players moving slowly. Both can be switched off for ablation.

Every number in PARAMS is a starting point, not a measurement. Replace them with what the EDA
measures (spell lengths, speeds during D, how often the nearest player is not the owner), and
remember: 17 public possessions cannot choose between two parameter sets. See EVALUATION.md.
"""

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "starter"))
from games import GAME, GAMES, half_video_blocks, require, source_frames  # noqa: E402
from baseline import team_of_each_track, team_names, write_submission  # noqa: E402

# States
H, A, D = 0, 1, 2
STATE_LABELS = np.array(["H", "A", "D"])
# Observations of the nearest tracked player
NEAR_H, NEAR_A, NO_BALL = 0, 1, 2
# Mean player speed bins (m/s): [0, SLOW) slow, [SLOW, FAST) medium, >= FAST fast
NO_SPEED = -1

# Params -- starting points, to be replaced by EDA measurements
PARAMS = {
    # Expected length of a possession spell and of a dead-ball stretch, in seconds.
    "possession_s": 12.0,
    "dead_s": 8.0,
    # When a possession ends, how often it goes to the other team (rest goes to D).
    "p_turnover": 0.5,
    # P(nearest player is from the owning team | ball tracked, ball alive).
    "p_near_owner": 0.75,
    # P(ball tracked | state). Dead ball is assumed slightly less tracked than live play.
    "p_seen_alive": 0.60,
    "p_seen_dead": 0.50,
    # P(ball outside the pitch lines | ball tracked, state), with a margin in metres.
    "out_margin_m": 0.5,
    "p_out_alive": 0.005,
    "p_out_dead": 0.30,
    # Mean player speed bins and their likelihoods per state.
    "speed_slow": 1.0,
    "speed_fast": 2.0,
    "p_speed_alive": (0.05, 0.35, 0.60),
    "p_speed_dead": (0.40, 0.40, 0.20),
    # Initial state probabilities at the start of each half (a half starts with a kickoff).
    "p_start": (0.05, 0.05, 0.90),
    # Weight on the per-frame log-likelihoods. Consecutive frames are nearly identical, so
    # treating each as independent evidence over-counts it and makes the decoder switch on a
    # half-second of contrary frames. A weight w means roughly 1/w frames count as one
    # independent observation. 1.0 = no correction (the first version, which fragmented).
    # 0.2 chosen on 2026-10-26: plausible possession counts on the full match.
    "emit_weight": 0.2,
}

FIELD_SEP = ":"
GROUP_SEP = ";"
MISSING = "N"


def read_observations(raw_path, team_of_track, n_frames, pitch, out_margin):
    """Per video frame: nearest-player team, ball-out flag, mean player speed.

    Same raw format and same nearest-player rule as starter/baseline.py, so the HMM sees exactly
    the baseline's evidence plus two dead-ball cues.
    """
    length, width = pitch
    near = np.full(n_frames, NO_BALL, dtype=np.int8)
    ball_out = np.zeros(n_frames, dtype=bool)
    mean_speed = np.full(n_frames, np.nan)

    with open(raw_path) as handle:
        for line in handle:
            parts = line.split(FIELD_SEP)
            if len(parts) != 3:
                continue
            frame = int(parts[0]) - 1  # frame_id counts from 1, submissions from 0
            if not 0 <= frame < n_frames:
                continue

            xs, ys, teams, speeds = [], [], [], []
            for slot, group in enumerate(parts[1].split(GROUP_SEP)):
                if not group or group[0] == MISSING:
                    continue
                values = group.split(",")
                xs.append(float(values[0]) * length)
                ys.append(float(values[1]) * width)
                teams.append(team_of_track[slot])
                if len(values) > 2 and values[2] and values[2][0] != MISSING:
                    speeds.append(float(values[2]))
            if speeds:
                mean_speed[frame] = float(np.mean(speeds))

            ball = parts[2].strip()
            if not ball or ball[0] == MISSING:
                continue
            values = ball.split(",")
            bx, by = float(values[0]) * length, float(values[1]) * width
            ball_out[frame] = (bx < -out_margin or bx > length + out_margin
                               or by < -out_margin or by > width + out_margin)
            if xs:
                dist = (np.array(xs) - bx) ** 2 + (np.array(ys) - by) ** 2
                near[frame] = NEAR_H if teams[int(np.argmin(dist))] == 0 else NEAR_A
    return near, ball_out, mean_speed


def log_emissions(near, ball_out, mean_speed, p, use_out=True, use_speed=True):
    """log P(observations of each frame | state), shape (n_frames, 3). Naive Bayes over cues."""
    n = len(near)
    seen = near != NO_BALL
    logp = np.zeros((n, 3))

    # Nearest player, including "ball not tracked"
    po, ps_a, ps_d = p["p_near_owner"], p["p_seen_alive"], p["p_seen_dead"]
    table = np.array([
        # NEAR_H              NEAR_A                NO_BALL
        [ps_a * po,         ps_a * (1 - po),      1 - ps_a],  # H
        [ps_a * (1 - po),   ps_a * po,            1 - ps_a],  # A
        [ps_d * 0.5,        ps_d * 0.5,           1 - ps_d],  # D
    ])
    logp += np.log(table[:, near]).T

    # Ball outside the pitch lines (only where the ball is tracked)
    if use_out:
        p_out = np.array([p["p_out_alive"], p["p_out_alive"], p["p_out_dead"]])
        out_term = np.where(ball_out[:, None], np.log(p_out), np.log(1 - p_out))
        logp += np.where(seen[:, None], out_term, 0.0)

    # Mean player speed
    if use_speed:
        bins = np.full(n, NO_SPEED, dtype=np.int8)
        ok = ~np.isnan(mean_speed)
        bins[ok] = np.digitize(mean_speed[ok], [p["speed_slow"], p["speed_fast"]])
        speed_table = np.log(np.array([p["p_speed_alive"], p["p_speed_alive"],
                                       p["p_speed_dead"]]))  # (3 states, 3 bins)
        has = bins != NO_SPEED
        logp[has] += speed_table[:, bins[has]].T
    return p["emit_weight"] * logp


def log_transitions(p, fps):
    """3x3 log transition matrix from expected spell lengths in seconds."""
    leave_poss = 1.0 / (p["possession_s"] * fps)
    leave_dead = 1.0 / (p["dead_s"] * fps)
    turn = p["p_turnover"]
    trans = np.array([
        [1 - leave_poss,          leave_poss * turn,       leave_poss * (1 - turn)],
        [leave_poss * turn,       1 - leave_poss,          leave_poss * (1 - turn)],
        [leave_dead * 0.5,        leave_dead * 0.5,        1 - leave_dead],
    ])
    return np.log(trans)


def viterbi(log_emit, log_trans, log_start):
    """Most likely state sequence. log_emit (n, k), log_trans (k, k), log_start (k,)."""
    n, k = log_emit.shape
    back = np.empty((n, k), dtype=np.int8)
    score = log_start + log_emit[0]
    for t in range(1, n):
        cand = score[:, None] + log_trans  # (from, to)
        back[t] = np.argmax(cand, axis=0)
        score = cand[back[t], np.arange(k)] + log_emit[t]
    path = np.empty(n, dtype=np.int8)
    path[-1] = int(np.argmax(score))
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def decode(log_emit, n_frames, game, p, fps):
    """Run Viterbi separately on each graded half; X everywhere else."""
    labels = np.full(n_frames, "X", dtype="<U1")
    log_trans = log_transitions(p, fps)
    log_start = np.log(np.array(p["p_start"]))
    for half, first, last in half_video_blocks(game):
        path = viterbi(log_emit[first:last + 1], log_trans, log_start)
        labels[first:last + 1] = STATE_LABELS[path]
    return labels


def spells(labels):
    """Possession spells (maximal runs of H or A) inside graded frames: count and mean seconds."""
    runs, current, length = [], None, 0
    for label in labels:
        if label == current:
            length += 1
            continue
        if current in ("H", "A"):
            runs.append(length)
        current, length = label, 1
    if current in ("H", "A"):
        runs.append(length)
    return len(runs), (np.mean(runs) if runs else 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="hmm_baseline", help="output file stem")
    parser.add_argument("--out", default=os.path.join(ROOT, "evaluation", "results"))
    parser.add_argument("--no-out-cue", action="store_true", help="ignore ball-out-of-pitch cue")
    parser.add_argument("--no-speed-cue", action="store_true", help="ignore player-speed cue")
    parser.add_argument("--possession-s", type=float, default=PARAMS["possession_s"])
    parser.add_argument("--dead-s", type=float, default=PARAMS["dead_s"])
    parser.add_argument("--emit-weight", type=float, nargs="+", default=[PARAMS["emit_weight"]],
                        help="one or more weights; each writes <name>_w<weight>.csv")
    args = parser.parse_args()

    p = dict(PARAMS, possession_s=args.possession_s, dead_s=args.dead_s)
    game = GAME
    fps = GAMES[game]["fps"]
    n_frames = source_frames("tactical", game)
    meta_path, raw_path = require(["atd_meta", "atd_raw"], game)

    home, away = team_names(meta_path)
    print("teams: H = {}, A = {}".format(home, away))
    print("reading {} ...".format(os.path.basename(raw_path)))
    near, ball_out, mean_speed = read_observations(
        raw_path, team_of_each_track(meta_path), n_frames, GAMES[game]["pitch"],
        p["out_margin_m"])

    for weight in args.emit_weight:
        p["emit_weight"] = weight
        log_emit = log_emissions(near, ball_out, mean_speed, p,
                                 use_out=not args.no_out_cue, use_speed=not args.no_speed_cue)
        labels = decode(log_emit, n_frames, game, p, fps)

        name = "{}_w{:g}".format(args.name, weight)
        path = write_submission(os.path.join(args.out, "{}.csv".format(name)), labels)
        print("\n{}  (emit weight {:g})".format(name, weight))
        for half, first, last in half_video_blocks(game):
            block = labels[first:last + 1]
            n_spells, mean_len = spells(block)
            counts = {s: int(np.sum(block == s)) for s in ("H", "A", "D")}
            n_dead = int(np.sum((block[1:] == "D") & (block[:-1] != "D")))
            print("  half {}: H {:>6}  A {:>6}  D {:>6}   possessions {:>4}  mean {:5.1f} s"
                  "   dead-ball stretches {:>4}".format(
                      half, counts["H"], counts["A"], counts["D"], n_spells, mean_len / fps,
                      n_dead))
        print("  wrote", os.path.relpath(path, ROOT))
    print("\nNow:  python evaluation/validate_submission.py <file>")
    print("      python evaluation/run_evaluation.py")


if __name__ == "__main__":
    main()
