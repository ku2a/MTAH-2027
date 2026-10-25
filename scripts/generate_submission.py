import csv
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from mtah_2027.atd import load


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = REPO_ROOT / "out" / "submission.csv"
SMART_TAGGING_PATH = (
    REPO_ROOT / "raw" / "tactical" / "BAR-ATH_tactical_smart_tagging.xml"
)

FPS = 25
RADIO_SUAVIZADO = 50
FRAMES_CONFIRMACION_CAMBIO = 40
MAX_RETROCESO_PARADO = 15 * FPS
RACHA_VISIBLE = 12
AJUSTE_REANUDACION = -10

KICKOFFS_PUBLICADOS = {
    "1st Half": 11185,
    "2nd Half": 113742,
}

BLOQUES_EVALUADOS = (
    (11185, 90652),
    (110808, 190198),
)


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
    return resultado


def confirmar_cambios_equipo(labels, frames_minimos):
    """Descarta cambios H/A que no se mantengan durante suficientes frames."""
    resultado = np.asarray(labels).copy()
    equipo_confirmado = None
    equipo_candidato = None
    inicio_candidato = None
    duracion_candidato = 0

    for frame, label in enumerate(labels):
        if label not in ("H", "A"):
            equipo_candidato = None
            inicio_candidato = None
            duracion_candidato = 0
            continue

        if equipo_confirmado is None:
            equipo_confirmado = label

        if label == equipo_confirmado:
            equipo_candidato = None
            inicio_candidato = None
            duracion_candidato = 0
            continue

        if label != equipo_candidato:
            equipo_candidato = label
            inicio_candidato = frame
            duracion_candidato = 1
        else:
            duracion_candidato += 1

        if duracion_candidato >= frames_minimos:
            resultado[inicio_candidato : frame + 1] = equipo_candidato
            equipo_confirmado = equipo_candidato
            equipo_candidato = None
            inicio_candidato = None
            duracion_candidato = 0
        else:
            resultado[frame] = equipo_confirmado

    return resultado


def cargar_reanudaciones(ruta_xml):
    """Lee los intervalos SET PIECES y los convierte a frames del vídeo táctico."""
    reanudaciones = []
    for instancia in ET.parse(ruta_xml).iter("instance"):
        codigo = (instancia.findtext("code") or "").strip().casefold()
        if codigo != "set pieces":
            continue

        etiquetas = {
            etiqueta.findtext("group"): etiqueta.findtext("text")
            for etiqueta in instancia.findall("label")
        }
        reanudaciones.append(
            {
                "inicio": round(float(instancia.findtext("start")) * FPS),
                "fin": round(float(instancia.findtext("end")) * FPS),
                "tipo": etiquetas.get("Type"),
                "parte": etiquetas.get("Half"),
            }
        )
    return reanudaciones


def calcular_desfase_reanudacion(reanudaciones):
    """Estima cuántos frames después del inicio del tag ocurre el saque."""
    desfases = []
    for evento in reanudaciones:
        if evento["tipo"] == "Kick Off (Start)" and evento["parte"] in KICKOFFS_PUBLICADOS:
            desfases.append(KICKOFFS_PUBLICADOS[evento["parte"]] - evento["inicio"])

    if not desfases:
        raise ValueError("no se encontraron los dos kick-offs en Smart Tagging")
    return int(round(float(np.median(desfases))))


def detectar_balon_parado(tracking, reanudaciones):
    """Detecta intervalos D alrededor de las reanudaciones automáticas."""
    mascara = np.zeros(tracking.n_frames, dtype=bool)
    desfase = calcular_desfase_reanudacion(reanudaciones)

    for evento in reanudaciones:
        inicio_tag = evento["inicio"]

        if evento["tipo"] == "Kick Off (Start)" and evento["parte"] in KICKOFFS_PUBLICADOS:
            reanudacion = KICKOFFS_PUBLICADOS[evento["parte"]]
        else:
            reanudacion = inicio_tag + desfase + AJUSTE_REANUDACION

        reanudacion = min(reanudacion, evento["fin"], tracking.n_frames)
        limite = max(0, inicio_tag - MAX_RETROCESO_PARADO)
        inicio_parado = inicio_tag
        visibles_seguidos = 0

        for frame in range(inicio_tag - 1, limite - 1, -1):
            inicio_parado = frame
            if tracking.balon_visible[frame]:
                visibles_seguidos += 1
                if visibles_seguidos >= RACHA_VISIBLE:
                    inicio_parado = frame + RACHA_VISIBLE
                    break
            else:
                visibles_seguidos = 0

        mascara[inicio_parado:reanudacion] = True

    # La evaluación de la segunda parte empieza antes del saque inicial.
    mascara[110808:KICKOFFS_PUBLICADOS["2nd Half"]] = True
    return mascara, desfase


def mascara_evaluada(n_frames):
    """Frames de las dos partes; fuera de ellos la entrega puede abstenerse con X."""
    mascara = np.zeros(n_frames, dtype=bool)
    for inicio, fin in BLOQUES_EVALUADOS:
        mascara[inicio:fin] = True
    return mascara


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
    labels = confirmar_cambios_equipo(labels, FRAMES_CONFIRMACION_CAMBIO)

    reanudaciones = cargar_reanudaciones(SMART_TAGGING_PATH)
    balon_parado, desfase_reanudacion = detectar_balon_parado(tracking, reanudaciones)
    labels[balon_parado] = "D"
    labels[~mascara_evaluada(tracking.n_frames)] = "X"

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["frame", "label"])
        writer.writerows(enumerate(labels))

    print(f"Generados {tracking.n_frames} frames")
    print(f"Suavizado temporal: +/-{RADIO_SUAVIZADO} frames")
    print(f"Confirmación de cambio de equipo: {FRAMES_CONFIRMACION_CAMBIO} frames")
    print(f"Reanudaciones automáticas: {len(reanudaciones)}")
    print(f"Desfase estimado hasta el saque: {desfase_reanudacion} frames")
    print(f"Ajuste de reanudación: {AJUSTE_REANUDACION} frames")
    print(f"H: {np.count_nonzero(labels == 'H')}")
    print(f"A: {np.count_nonzero(labels == 'A')}")
    print(f"D: {np.count_nonzero(labels == 'D')}")
    print(f"X: {np.count_nonzero(labels == 'X')}")
    print(f"Entrega escrita en: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
