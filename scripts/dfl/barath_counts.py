"""Jugadores visibles por frame jugado de BAR-ATH, para la aumentación 'tipo cámara' del modelo de D
de la v6 (deadlib.truncate_like). Se guarda en la caché local y NO se imprime nada frame a frame.

    ..\more-than-a-hack-2027\.venv\Scripts\python.exe barath_counts.py

Como en la v6: solo slots con posición y velocidad (fuera los interpolados fuera de plano) y como
mucho 11 por equipo (aproxima el dedupe). Frames jugados = partes oficiales desde cada saque.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OFFICIAL = os.path.join(os.path.dirname(HERE), "more-than-a-hack-2027")
sys.path.insert(0, OFFICIAL)
sys.path.insert(0, os.path.join(OFFICIAL, "starter"))
from games import GAME, half_video_blocks, require, source_frames  # noqa: E402
from baseline import team_of_each_track  # noqa: E402

# Bloques puntuados oficiales (games.half_video_blocks, fin incluido -> intervalo semiabierto). Antes (hasta el
# 04/11) llevaba la 2ª parte desde 113.742, una constante ligada a un frame del partido (RULES.md); el fichero
# antiguo, barath_counts_v6.npy, se conserva solo para reproducir e1_v2 (exp-085).
PLAY = [(a, b + 1) for _, a, b in half_video_blocks(GAME)]
OUT = os.path.join(os.environ["MTAH_DATA_DIR"], "cache", "barath_counts_blocks.npy")  # = dfllib.COUNTS_BLOCKS


def main():
    meta_path, raw_path = require(["atd_meta", "atd_raw"], GAME)
    team = team_of_each_track(meta_path)
    n = source_frames("tactical", GAME)
    cnt = np.zeros((n, 2), np.int16)
    with open(raw_path) as handle:
        for line in handle:
            parts = line.split(":")
            if len(parts) != 3:
                continue
            f = int(parts[0]) - 1
            for slot, g in enumerate(parts[1].split(";")):
                if not g or g[0] == "N":
                    continue
                v = g.split(",")
                if len(v) > 2 and v[2] and v[2][0] != "N":
                    cnt[f, team[slot]] += 1
    counts = np.minimum(cnt, 11).sum(1)
    play = np.zeros(n, bool)
    for a, b in PLAY:
        play[a:b] = True
    np.save(OUT, counts[play].astype(np.int16))
    print("guardado: %d frames; media %.1f jugadores visibles (p10 %d, p90 %d)" % (
        play.sum(), counts[play].mean(), np.percentile(counts[play], 10), np.percentile(counts[play], 90)))


if __name__ == "__main__":
    main()
