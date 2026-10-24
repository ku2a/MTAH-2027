# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas"]
# ///
"""Cuanto cuesta cada tipo de error, medido con el scorer oficial.

Perturba el ground truth publico de formas controladas y puntua el resultado con
`evaluation/possession_metrics.py` del repo oficial. Sirve para ver de donde viene
la discrepancia entre macroF1 y spellF1 con numeros en vez de con intuicion.

    uv run scripts/sensibilidad_metrica.py

Todas las perturbaciones se aplican solo dentro de la ventana con etiquetas
(11185-18684); fuera el GT es X y no se puntua.
"""

import os
import sys

import numpy as np


def _find_root(start):
    """Raiz del repo: el primer directorio hacia arriba que tenga pyproject.toml."""
    directory = os.path.dirname(os.path.abspath(start))
    while True:
        if os.path.isfile(os.path.join(directory, "pyproject.toml")):
            return directory
        parent = os.path.dirname(directory)
        if parent == directory:
            raise SystemExit("no encuentro la raiz del repo desde " + os.path.abspath(start))
        directory = parent


ROOT = _find_root(__file__)
OFICIAL = os.path.join(os.path.dirname(ROOT), "more-than-a-hack-2027")
sys.path.insert(0, os.path.join(OFICIAL, "evaluation"))
import possession_metrics as pm  # noqa: E402

GT_CSV = os.path.join(OFICIAL, "evaluation", "gt", "BAR-ATH_possession_gt_public.csv")
H, A, D, X = pm.H, pm.A, pm.D, pm.X
VENTANA = (11185, 18685)  # half-open


def spells(codes):
    """[(inicio, fin, code)] runs maximales de H o A dentro de la ventana."""
    lo, hi = VENTANA
    out, start = [], lo
    for i in range(lo + 1, hi + 1):
        if i == hi or codes[i] != codes[start]:
            if codes[start] in (H, A):
                out.append((start, i, int(codes[start])))
            start = i
    return out


# -- perturbaciones ----------------------------------------------------------------------

def identidad(gt):
    return gt.copy()


def partir_posesiones(gt):
    """Un unico frame de D en el centro de cada posesion.

    El caso que mejor separa las dos metricas: casi todos los frames siguen bien.
    """
    pred = gt.copy()
    for start, stop, _ in spells(gt):
        pred[(start + stop) // 2] = D
    return pred


def fundir_posesiones(gt):
    """Ningun balon muerto: cada D se rellena con la etiqueta anterior."""
    pred = gt.copy()
    lo, hi = VENTANA
    for i in range(lo, hi):
        if pred[i] == D:
            pred[i] = pred[i - 1] if i > lo else H
    return pred


def retrasar(gt, frames):
    """Todo el etiquetado llega `frames` tarde. Simula un detector causal."""
    pred = gt.copy()
    lo, hi = VENTANA
    pred[lo + frames:hi] = gt[lo:hi - frames]
    return pred


def ruido(gt, fraccion, seed=0):
    """Cambia una fraccion de frames sueltos a una etiqueta distinta al azar."""
    rng = np.random.RandomState(seed)
    pred = gt.copy()
    lo, hi = VENTANA
    idx = rng.choice(np.arange(lo, hi), int((hi - lo) * fraccion), replace=False)
    pred[idx] = (pred[idx] + rng.randint(1, 3, len(idx))) % 3
    return pred


def parpadeo(gt, cada, largo, seed=0):
    """Cada `cada` frames mete un tramo de `largo` del equipo contrario.

    Es el modo de fallo del baseline sin suavizar: decisiones por frame que oscilan.
    """
    rng = np.random.RandomState(seed)
    pred = gt.copy()
    lo, hi = VENTANA
    for i in range(lo, hi - largo, cada):
        if pred[i] in (H, A) and rng.rand() < 0.5:
            pred[i:i + largo] = A if pred[i] == H else H
    return pred


CASOS = [
    ("perfecto", identidad),
    ("1 frame de D en mitad de cada posesion", partir_posesiones),
    ("sin balon muerto (los D se funden)", fundir_posesiones),
    ("8 frames tarde (0.32 s)", lambda gt: retrasar(gt, 8)),
    ("25 frames tarde (1 s)", lambda gt: retrasar(gt, 25)),
    ("75 frames tarde (3 s)", lambda gt: retrasar(gt, 75)),
    ("1% de frames sueltos mal", lambda gt: ruido(gt, 0.01)),
    ("5% de frames sueltos mal", lambda gt: ruido(gt, 0.05)),
    ("parpadeo: 10 frames cada 250", lambda gt: parpadeo(gt, 250, 10)),
    ("parpadeo: 10 frames cada 100", lambda gt: parpadeo(gt, 100, 10)),
]


def main():
    gt = pm.label_codes(pm.read_label_csv(GT_CSV))
    n_gt = len(spells(gt))

    print("ventana publica: frames {}..{}, {} posesiones reales\n".format(
        VENTANA[0], VENTANA[1] - 1, n_gt))
    print("{:<42} {:>8} {:>9} {:>7} {:>8}".format(
        "caso", "macroF1", "spellF1", "poses", "aciertos"))
    print("-" * 78)

    for nombre, funcion in CASOS:
        pred = funcion(gt)
        resultado = pm.evaluate(gt, pred)
        acierto = float(np.mean(pred[VENTANA[0]:VENTANA[1]] == gt[VENTANA[0]:VENTANA[1]]))
        print("{:<42} {:>8.4f} {:>9.4f} {:>7} {:>7.1%}".format(
            nombre, resultado["macro_f1"], resultado["spell_f1_mean"],
            resultado["n_pred_spells"], acierto))

    print("\n'poses' = posesiones predichas (reales: {}).".format(n_gt))
    print("'aciertos' = frames con la etiqueta correcta, la vision de clasificacion.")


if __name__ == "__main__":
    main()
