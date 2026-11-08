"""Modelo de huecos del balón de BAR-ATH para degradar la DFL (dfllib.degrade). Solo agregados.

    cd C:\\hack-lamasia\\pablo_v6
    .venv\\Scripts\\python.exe ..\\dfl\\barath_gap_model.py [--old]

Mide en lo puntuado la probabilidad por frame de empezar y de acabar un hueco, según el estado aproximado del
frame. Ese estado sale del modelo de balón parado entrenado solo con datos externos (Metrica + DFL,
make_v6_external.dead_md) y decodificado con dead_only, sin verdad y sin nada ajustado en este partido. Escribe las
6 cifras en barath_gap_model.json, junto a este script. El JSON es un derivado de los datos del reto: no se sube.

--old repite la versión anterior, con el HMM de peso 0,2 como estado (ese peso se eligió en parte con la ventana
pública): solo para comparar, no escribe nada.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import make_v6_external as ext  # noqa: E402  (añade las rutas de la v6)

import numpy as np  # noqa: E402

import dfllib  # noqa: E402
import featlib  # noqa: E402
import make_submission as ms  # noqa: E402
from hmm3 import dead_only  # noqa: E402

OUT = dfllib.GAP_MODEL  # en MTAH_DATA_DIR/cache: es un derivado de BAR-ATH
OLD_PROXY = os.path.join(os.path.dirname(HERE), "more-than-a-hack-2027", "evaluation", "results", "hmm_baseline_w0.2.csv")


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


def main(old=False):
    dfllib.forbid_public_truth()  # la verdad pública no se carga: si algo lo intenta, falla
    halves = dfllib.official_halves()  # bloques puntuados oficiales (games.half_video_blocks)
    tr = featlib.load_tracking()
    seen = tr.balon_visible
    graded = np.zeros(len(seen), bool)
    for a, b in halves:
        graded[a:b] = True
    if old:
        import pandas as pd
        dead = pd.read_csv(OLD_PROXY, keep_default_na=False)["label"].values == "D"
    else:
        p_dead, prior_d = ext.dead_md(tr)
        dead = np.zeros(len(seen), bool)
        for a, b in halves:
            dead[a:b] = dead_only(p_dead[a:b], prior_d, **ms.D_PARAMS)
    stats = gap_stats(seen, dead, graded)
    print(f"estado D en lo puntuado: {dead[graded].mean():.1%}")
    for k, v in stats.items():
        print(f"  {k:<5} P(falta) {v['p_falta']:.3f}  P(empieza | visible) {v['p_empieza']:.4f}  P(acaba | ausente) {v['p_acaba']:.4f}")
    if not old:
        with open(OUT, "w") as f:
            json.dump(stats, f, indent=1)
        print(f"-> {OUT}")


if __name__ == "__main__":
    main("--old" in sys.argv)
