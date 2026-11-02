"""Modelo de huecos del balón de BAR-ATH para degradar la DFL (dfllib.degrade). Solo agregados.

    ..\\more-than-a-hack-2027\\.venv\\Scripts\\python.exe barath_gap_model.py

Mide en lo puntuado la probabilidad por frame de empezar y de acabar un hueco, según el estado aproximado del
frame (proxy sin verdad: la salida del HMM con peso 0,2, scripts/hmm_baseline_v2.py). Escribe las 6 cifras en
barath_gap_model.json, junto a este script. El JSON es un derivado de los datos del reto: no se sube al repo.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OFFICIAL = os.path.join(os.path.dirname(HERE), "more-than-a-hack-2027")
sys.path.insert(0, OFFICIAL)
sys.path.insert(0, os.path.join(OFFICIAL, "evaluation"))
from games import GAME, half_video_blocks, require, source_frames  # noqa: E402
import possession_metrics as pm  # noqa: E402

PROXY = os.path.join(OFFICIAL, "evaluation", "results", "hmm_baseline_w0.2.csv")


def ball_seen(raw_path, n_frames):
    seen = np.zeros(n_frames, dtype=bool)
    with open(raw_path) as handle:
        for line in handle:
            parts = line.split(":")
            if len(parts) != 3:
                continue
            b = parts[2].strip()
            if b and b[0] != "N":
                seen[int(parts[0]) - 1] = True
    return seen


def gap_stats(seen, state_dead, graded):
    """Probabilidades por frame de empezar/terminar un hueco según el estado del frame."""
    out = {}
    for name, mask in (("vivo", ~state_dead), ("D", state_dead)):
        m = graded & mask
        prev_seen, cur_seen = seen[:-1], seen[1:]
        mm = m[1:] & graded[:-1]
        start = np.sum(mm & prev_seen & ~cur_seen) / max(1, np.sum(mm & prev_seen))
        end = np.sum(mm & ~prev_seen & cur_seen) / max(1, np.sum(mm & ~prev_seen))
        out[name] = {"p_falta": float(1 - seen[m].mean()), "p_empieza": float(start), "p_acaba": float(end)}
    return out


def main(out_path=os.path.join(HERE, "barath_gap_model.json")):
    raw_path = require(["atd_raw"], GAME)[0]
    n_frames = source_frames("tactical", GAME)
    seen = ball_seen(raw_path, n_frames)
    graded = np.zeros(n_frames, dtype=bool)
    for _, first, last in half_video_blocks(GAME):
        graded[first:last + 1] = True
    dead = pm.read_label_csv(PROXY)["label"].values == "D"
    stats = gap_stats(seen, dead, graded)
    with open(out_path, "w") as f:
        json.dump(stats, f, indent=1)
    print(f"modelo de huecos -> {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
