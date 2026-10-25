import csv
from pathlib import Path

import numpy as np

from mtah_2027.atd import load


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = REPO_ROOT / "out" / "submission.csv"
RADIO_SUAVIZADO = 50


def suavizar(labels, radio):
    labels = np.asarray(labels)

    acumulado_local = np.concatenate(([0], np.cumsum(labels == "H")))
    acumulado_visitante = np.concatenate(([0], np.cumsum(labels == "A")))

    frames = np.arange(len(labels))
    inicio = np.maximum(0, frames - radio)
    fin = np.minimum(len(labels), frames + radio + 1)

    votos_local = acumulado_local[fin] - acumulado_local[inicio]
    votos_visitante = acumulado_visitante[fin] - acumulado_visitante[inicio]

    resultado = np.full(len(labels), "D", dtype="<U1")
    hay_equipo = (votos_local + votos_visitante) > 0
    resultado[hay_equipo] = np.where(
        votos_local[hay_equipo] >= votos_visitante[hay_equipo], "H", "A"
    )
    return resultado.tolist()


def main() -> None:
    tracking = load(fuente="tactical")
    slots_mas_cercanos = tracking.mas_cercano_al_balon()

    labels_crudas = []
    for slot in slots_mas_cercanos:
        if slot == -1:
            label = "D"
        elif tracking.es_local[slot]:
            label = "H"
        else:
            label = "A"
        labels_crudas.append(label)

    labels = suavizar(labels_crudas, RADIO_SUAVIZADO)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["frame", "label"])
        writer.writerows(enumerate(labels))

    print(f"Generados {tracking.n_frames} frames")
    print(f"Suavizado temporal: +/-{RADIO_SUAVIZADO} frames")
    print(f"H: {labels.count('H')}")
    print(f"A: {labels.count('A')}")
    print(f"D: {labels.count('D')}")
    print(f"Entrega escrita en: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
