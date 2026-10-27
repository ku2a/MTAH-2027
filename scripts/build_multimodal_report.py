"""Build the Spanish report from measured outputs, without changing any model."""
from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                               SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "out" / "multimodal"
DEST = ROOT / "output" / "pdf"
TMP = ROOT / "tmp" / "pdfs"
NAVY = colors.HexColor("#102B46")
TEAL = colors.HexColor("#007D82")
PALE = colors.HexColor("#EEF5F7")
NAMES = {"baseline_preserved": "Baseline anterior", "tracking_states": "Tracking + estados",
         "tracking_audio": "Tracking + audio", "fusion_global": "Fusión global",
         "fusion_field": "Fusión con máscara"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    run = read(BASE / "run.json")
    audit = read(BASE / "audit.json")
    sensitivity = read(BASE / "metric_sensitivity.json")
    models = read(BASE / "models" / "manifest.json")
    order = run["config"]["variants"]
    reports = {name: read(BASE / "evaluation" / "reports" / f"{name}.json") for name in order}
    DEST.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(9, 3.1))
    vals = np.array([reports[name]["spell_f1_mean"] for name in order])
    low = np.array([reports[name]["spell_bootstrap_low"] for name in order])
    high = np.array([reports[name]["spell_bootstrap_high"] for name in order])
    ax.bar(x, vals, color=["#648396"] + ["#007D82"] * 4, width=0.55)
    # Bootstrap intervals need not contain the point estimate: draw absolute bounds.
    ax.vlines(x, low, high, color="#102B46", linewidth=1.5)
    ax.hlines(low, x - 0.08, x + 0.08, color="#102B46")
    ax.hlines(high, x - 0.08, x + 0.08, color="#102B46")
    ax.axhline(0.75, linestyle="--", color="#C87329", label="Objetivo 0,75")
    ax.axhline(0.9, linestyle=":", color="#A24444", label="Aspiración 0,90")
    ax.set_xticks(x, [NAMES[n].replace(" + ", "\n+ ").replace(" con ", "\ncon ") for n in order], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("spellF1 público")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    chart = TMP / "measured_scores.png"
    fig.savefig(chart, dpi=180)
    plt.close(fig)

    cases = sensitivity["cases"]
    fig, ax = plt.subplots(figsize=(9, 3))
    xx = np.arange(len(cases))
    ax.plot(xx, [c["macro_f1"] for c in cases.values()], "o-", label="macroF1", color="#007D82")
    ax.plot(xx, [c["spell_f1_mean"] for c in cases.values()], "s-", label="spellF1", color="#C87329")
    ax.set_xticks(xx, ["Perfecto", "+1 frame", "+8 frames", "+25 frames", "+50 frames", "Errores\naislados"], fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=False)
    ax.set_ylabel("Puntuación sintética")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    synth = TMP / "synthetic_metrics.png"
    fig.savefig(synth, dpi=180)
    plt.close(fig)

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CoverTitle", fontName="Helvetica-Bold", fontSize=29,
                              leading=33, textColor=NAVY, spaceAfter=18))
    styles.add(ParagraphStyle(name="SectionTitle", fontName="Helvetica-Bold", fontSize=20,
                              leading=25, textColor=NAVY, spaceAfter=16))
    styles.add(ParagraphStyle(name="BodyES", fontName="Helvetica", fontSize=10.2,
                              leading=15, spaceAfter=10, textColor=colors.HexColor("#253849")))
    styles.add(ParagraphStyle(name="SmallES", parent=styles["BodyES"], fontSize=8.5, leading=12))
    styles.add(ParagraphStyle(name="SubES", fontName="Helvetica-Bold", fontSize=12,
                              leading=16, spaceAfter=7, spaceBefore=9, textColor=TEAL))
    styles.add(ParagraphStyle(name="CodeES", fontName="Courier", fontSize=7.5,
                              leading=11, spaceAfter=8, backColor=PALE, borderPadding=7))
    story = []

    def para(text, style="BodyES"):
        return Paragraph(text, styles[style])

    def p(text, style="BodyES"):
        story.append(para(text, style))

    def table(rows, widths=None):
        cells = [[para(str(c), "SmallES") for c in row] for row in rows]
        obj = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
        obj.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), PALE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 5), ("LINEBELOW", (0, 0), (-1, 0), 1, TEAL),
            ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#D9E3E9"))]))
        story.append(obj)
        story.append(Spacer(1, 10))

    def page(title):
        if story:
            story.append(PageBreak())
        p(title, "SectionTitle")

    baseline = reports["baseline_preserved"]
    field = reports["fusion_field"]
    observed_max = max(r["spell_f1_mean"] for r in reports.values())
    extraction = run["feature_metadata"]

    p("POSESIÓN MULTIMODAL", "SubES")
    p("Tracking, vídeo<br/>y silbatos", "CoverTitle")
    p("Informe técnico y pruebas reproducibles | 27 de octubre de 2026", "SmallES")
    p("Se implementan dos transformers congelados: VideoMAE para resumir la imagen y AST para "
      "resumir el sonido y detectar indicios de silbato. Un clasificador ligero y un modelo temporal "
      "los combinan con el tracking y las fases automáticas del partido.")
    status = "alcanzado en la ventana pública" if observed_max >= 0.75 else "NO alcanzado"
    p(f"<b>Objetivo solicitado: spellF1 de 0,75 o más. Estado: {status}.</b> "
      f"La mayor puntuación observada en las cinco variantes es {observed_max:.4f}. "
      "Esto no acredita el resultado del partido completo ni permite seleccionar un modelo usando el conjunto público.")
    p(f"Referencia anterior: <b>{baseline['spell_f1_mean']:.4f}</b>. "
      f"Fusión con máscara: <b>{field['spell_f1_mean']:.4f}</b>. "
      "Se conservó el CSV anterior; las variantes nuevas se guardan por separado.")
    story.append(Image(str(chart), width=17*cm, height=5.86*cm))
    p("Barras: puntuación medida con el evaluador oficial. Líneas verticales: intervalo bootstrap "
      "de percentiles 5-95, 1.000 réplicas. Son intervalos del 90%. La muestra pública tiene "
      f"{baseline['n_graded']} frames evaluados y {baseline['n_gt_spells']} posesiones.", "SmallES")
    p("Qué contiene el entregable", "SubES")
    p("Código de extracción, fusión, evaluación y generación de este informe; cinco CSV completos; "
      "manifiestos con revisiones y hashes; pruebas de integridad y un experimento sintético de métricas.")

    page("1. Arquitectura y datos")
    p("El resultado tiene una etiqueta por frame del vídeo táctico: H = local, A = visitante, "
      "D = balón parado, X = abstención. Las 199.319 filas mantienen exactamente el contrato del reto.")
    table([["Entrada", "Transformación", "Contribución"],
        ["Tracking", "Distancias por equipo, visibilidad y movimiento", "Probabilidad H/A y contexto D"],
        ["Smart Tagging", "Fases ofensivas/defensivas y reanudaciones", "Evidencia automática, no GT"],
        ["Vídeo táctico", "VideoMAE congelado; pooling global o de campo", "Embedding de 768 números"],
        ["Audio táctico", "AST congelado; espectrograma y sigmoid", "Embedding de 768 + score Whistle"],
        ["Fusión", "Escalado + PCA + regresión logística", "Probabilidad D; Viterbi produce H/A/D"]],
        [3.0*cm, 7.6*cm, 6.4*cm])
    p("Sincronización", "SubES")
    p("Imagen y audio proceden del mismo archivo táctico. Cada embedding corresponde al centro de un "
      "clip de 2 segundos, con avance de 1 segundo. Se interpolan las probabilidades hacia los frames "
      "de referencia a 25 fps. No se supone que broadcast y táctico estén sincronizados.")
    p("Los bloques de evaluación y los saques iniciales proceden de la configuración publicada por "
      "los organizadores y del baseline existente. No se añaden correcciones manuales vinculadas a "
      "frames concretos. Las fases defensivas invierten su equipo para obtener evidencia del atacante.")
    p("Procesamiento local", "SubES")
    p("Solo se descargan pesos públicos. Los vídeos, el audio extraído, los embeddings y las "
      "pseudoetiquetas se procesan y almacenan localmente en out/multimodal, ignorado por Git. "
      "No se sube el partido a servicios de inferencia ni se incluyen capturas del partido en este PDF.")
    p("El método funciona offline: los clips centrados, el suavizado y la decodificación temporal "
      "pueden utilizar información futura. No se presenta como un sistema en tiempo real.")

    page("2. Embeddings visuales y máscaras")
    p("Un embedding es un vector que resume un clip. Su parecido puede capturar movimiento, "
      "composición de la escena o contexto; no tiene significado automático de posesión o balón parado.")
    p("Extracción con VideoMAE", "SubES")
    p("Se usa MCG-NJU/videomae-base sin actualizar sus pesos. Cada clip contiene 16 frames a 8 fps. "
      "Se reduce la imagen a 224 x 126 y se añade padding negro hasta 224 x 224, conservando todo el "
      "campo en lugar de cortar los laterales. Se normaliza RGB a [-1, 1]. El modelo produce "
      "8 x 14 x 14 = 1.568 tokens de 768 componentes cada uno.")
    p("Pooling global: se promedian todos los tokens. Pooling de campo: se calcula una media "
      "ponderada por la superficie estimada del terreno dentro de cada token.")
    p("embedding_campo = suma(peso_token * token) / suma(peso_token)", "CodeES")
    p("Cómo se obtiene la máscara", "SubES")
    p("Se detecta césped verde en HSV, se toma el mayor contorno, se calcula su envolvente convexa "
      "y se dilata para incluir a los jugadores. Se elimina el padding, se reduce la máscara a la "
      "rejilla 14 x 14 y se promedia por parejas de frames. Si no aparece campo, se usa toda la "
      "imagen real. Es una aproximación del terreno; no segmenta de forma precisa jugadores ni balón.")
    p("Esta máscara solo pondera las salidas. No se ocultan píxeles ni se eliminan tokens de entrada. "
      "Tampoco es la máscara aleatoria de reconstrucción utilizada en el preentrenamiento de VideoMAE.")
    p("Límites que afectan a la precisión", "SubES")
    p("Reducir el vídeo puede hacer desaparecer el balón. El checkpoint no está especializado en "
      "posesión de fútbol y la máscara puede fallar con iluminación o césped atípicos. El avance "
      "de 1 segundo aporta contexto, pero no determina por sí solo el frame exacto de una reanudación. "
      "La geometría conserva el papel principal en H/A.")

    page("3. Silbatos y aprendizaje sin etiquetas humanas")
    p("Se usa AST AudioSet en vez de YAMNet para trabajar con los dos modelos en PyTorch y utilizar "
      "la GPU disponible. AST transforma audio en espectrogramas y aplica un transformer. El audio "
      "se convierte a mono de 16 kHz y se procesa en las mismas ventanas temporales del vídeo.")
    p("El score de silbato se obtiene con sigmoid del logit Whistle. AudioSet es multietiqueta; "
      "softmax obligaría a competir a sonidos que pueden coexistir. El score no está calibrado "
      "como probabilidad de pitido del árbitro. Puede responder a silbatos del público.")
    p("Los clips de 2 segundos se rellenan hasta la longitud esperada por AST. El preprocesador "
      "NumPy avisó de filtros mel vacíos; la inferencia terminó con salidas finitas. Esto se registra "
      "como limitación de preprocesamiento, no como evidencia de que el detector funcione bien.")
    p(f"En la extracción completa el máximo score Whistle fue "
      f"{extraction['max_whistle_score']:.4f}. La evidencia acústica del checkpoint es débil en "
      "este audio. No se bajó un umbral mirando el GT para forzar detecciones; hacen falta "
      "datos externos de silbatos arbitrales para validar esta rama.", "SmallES")
    p("Pseudoetiquetas de D/activo", "SubES")
    p("D: al menos el 95% del clip está dentro de una región de parada calculada desde las "
      "reanudaciones automáticas. Activo: no hay parada estimada, hay fase automática en más del "
      "75% del clip, balón visible en más del 75% y etiqueta H/A en al menos el 95%. El resto "
      "se excluye del entrenamiento. Ninguna persona escribe o corrige estas etiquetas.")
    p("La división es cronológica: primer 70% para entrenamiento y último 30% para validación, "
      "con un margen de 5 segundos a cada lado del corte. Escalado, imputación y PCA se ajustan "
      "solo en entrenamiento. Una regresión logística con pesos equilibrados y C=0,1 aprende D/activo.")
    rows = [["Variante", "Clips train / valid", "F1 pseudo", "Tiempo train"]]
    for name, q in run["pseudo_validation"].items():
        rows.append([NAMES[name], f"{q['train_clips']} / {q['valid_clips']}",
                     f"{q.get('pseudo_macro_f1', float('nan')):.4f}", f"{q['training_seconds']:.2f} s"])
    table(rows, [5*cm, 5*cm, 3.5*cm, 3.5*cm])
    p("Un F1 pseudo alto solo significa que se reproduce al profesor automático. No prueba "
      "que el profesor sea correcto. Las pseudoetiquetas heredan errores de Smart Tagging y "
      "del detector de parada; ese ruido limita lo que puede aprender el clasificador.", "SmallES")

    page("4. Fusión y coherencia temporal")
    p("Evidencia H/A", "SubES")
    p("Se calcula la distancia mínima de cada equipo al balón, se transforma su diferencia "
      "en una probabilidad suave y se filtra con una ventana de 25 frames. Cuando hay fases "
      "automáticas, aportan un peso fijo de 0,55. Sin observación del balón, la evidencia "
      "geométrica es neutral; ausencia de balón no se interpreta automáticamente como D.")
    p("Evidencia D", "SubES")
    p("El baseline aporta un prior de parada: 0,8 donde predice D y 0,08 donde predice H/A; "
      "la máscara de reanudaciones lo eleva a 0,95. El silbato añade hasta 0,2 solo donde ya "
      "hay un indicio de D. Esta decisión es conservadora: evita que un silbato aislado de la "
      "grada fuerce una parada, pero puede perder paradas que el baseline no detecta.")
    p("En la fusión se concatena tracking, embedding visual global o de campo, embedding de audio "
      "y score de silbato. El prior acústico y la probabilidad aprendida de D se promedian al 50%. "
      "No hay pesos seleccionados buscando mejorar la puntuación pública.")
    p("P(H) = (1 - P(D)) * P(local | activo)<br/>"
      "P(A) = (1 - P(D)) * (1 - P(local | activo))", "CodeES")
    p("Viterbi: estados H, A y D", "SubES")
    p("Un modelo de estados selecciona la secuencia completa de mayor coherencia. Usa el coste "
      "-log(P(estado)) y una penalización fija de 5 por cambiar de estado. La decodificación se "
      "reinicia entre bloques y preserva X fuera de ellos. Es un modelo de Markov con parámetros "
      "fijados por diseño, no un HMM entrenado con el ground truth del partido.")
    p("Cinco ablaciones", "SubES")
    p("Baseline anterior; tracking con estados; tracking con audio; fusión global; fusión con "
      "máscara. Las cinco salidas se generan antes de puntuar. El código no utiliza el GT para "
      "seleccionar un ganador y no reemplaza automáticamente el CSV anterior.")

    page("5. Qué métricas usar y por qué")
    table([["Métrica", "Qué comprueba", "Uso recomendado"],
        ["spellF1", "Posesiones completas, equipo y solapamiento temporal", "Principal: ranking oficial"],
        ["macroF1 y F1 de D", "Etiqueta por frame y detección de balón parado", "Diagnóstico; desempate"],
        ["transF1 +/-12 y +/-25", "Cambios correctos con tolerancia de 0,48 y 1 s", "Calidad de fronteras"],
        ["Latencia y p90 absoluto", "Retraso de las transiciones emparejadas", "Leer junto al número de aciertos"],
        ["Fragmentación, cantidad y duración", "División o fusión excesiva de posesiones", "Diagnóstico, no objetivo aislado"],
        ["Bootstrap por posesiones", "Incertidumbre de una muestra pequeña", "Acompañar cada puntuación"]],
        [4.5*cm, 7*cm, 5.5*cm])
    p("IoU temporal = duración de la intersección / duración de la unión. Para cada umbral "
      "0,3 / 0,4 / 0,5 / 0,6 / 0,7 se emparejan posesiones del mismo equipo una a una; se "
      "calcula F1 = 2TP / (2TP + FP + FN) y se promedian los cinco resultados.")
    story.append(Image(str(synth), width=17*cm, height=5.67*cm))
    p("Prueba sintética independiente del partido: los retrasos afectan de forma diferente a "
      "las dos métricas según la duración de las posesiones. Insertar cambios de un solo frame "
      "reduce mucho spellF1 con macroF1 todavía alto. El caso perfecto "
      "solo valida la métrica; su 1,0 no es un resultado del modelo.", "SmallES")
    p("Un aumento de alive/dead F1 puede coexistir con recall bajo de D: la implementación oficial "
      "trata el juego activo como positivo. Por ello este informe muestra el F1 y recall específicos "
      "de D. Una latencia pequeña entre solo unas pocas transiciones emparejadas tampoco "
      "demuestra buena detección de todas las transiciones.", "SmallES")

    page("6. Resultados medidos y alcance")
    rows = [["Variante", "spellF1", "macroF1", "F1 D", "Pos.", "transF1"]]
    for name in order:
        r = reports[name]
        rows.append([NAMES[name], f"{r['spell_f1_mean']:.4f}", f"{r['macro_f1']:.4f}",
                     f"{r['per_class']['D']['f1']:.4f}", str(r['n_pred_spells']),
                     f"{r['transitions']['25']['f1']:.4f}"])
    table(rows, [5.2*cm, 2.4*cm, 2.4*cm, 2.3*cm, 2*cm, 2.7*cm])
    rows = [["Variante", "Bootstrap spellF1 (90%)", "Recall D", "Fragmentación"]]
    for name in order:
        r = reports[name]
        rows.append([NAMES[name], f"{r['spell_bootstrap_low']:.4f} - {r['spell_bootstrap_high']:.4f}",
                     f"{r['per_class']['D']['recall']:.4f}", f"{r['fragmentation']:.2f}"])
    table(rows, [5.2*cm, 6.4*cm, 2.7*cm, 2.7*cm])
    p(f"Fusión con máscara frente a referencia: diferencia descriptiva de "
      f"{field['spell_f1_mean'] - baseline['spell_f1_mean']:+.4f} en spellF1 y "
      f"{field['macro_f1'] - baseline['macro_f1']:+.4f} en macroF1. "
      "La tabla no convierte la ventana pública en un conjunto para elegir pesos o variantes.")
    identical_audio = (run["submissions"]["tracking_states"]["sha256"] ==
                       run["submissions"]["tracking_audio"]["sha256"])
    p(f"<b>Hallazgos:</b> el F1 de D pasa de {baseline['per_class']['D']['f1']:.4f} "
      f"a {field['per_class']['D']['f1']:.4f}, pero la precisión de equipo sobre GT activo "
      f"baja de {baseline['team_acc_gt_alive']:.4f} a {field['team_acc_gt_alive']:.4f}. "
      "El aumento en detección de paradas no compensa la pérdida de calidad de H/A y de fronteras. "
      + ("Tracking con y sin refuerzo de silbato producen archivos exactamente idénticos. "
         if identical_audio else "El audio modifica algunas etiquetas del tracking. ")
      + "El experimento no demuestra una mejora global por añadir transformers.", "SmallES")
    p("El intervalo bootstrap utiliza las posesiones/segmentos de esta muestra, no frames "
      "independientes. Incluso un intervalo alto aquí no garantiza generalización al resto "
      "del partido. La banda aproximada de 0,04 publicada para el partido completo no sustituye "
      "al intervalo medido en estas 17 posesiones.")
    p("Sobre 0,75 y 0,90", "SubES")
    p("Son objetivos de calidad, no parámetros que el código pueda imponer. Este informe "
      "registra lo observado sin fabricar etiquetas ni seleccionar ajustes contra el test público. "
      "Alcanzarlos exige evidencia de validación independiente y una mejora real en detección "
      "de control y fronteras, no simplemente añadir un modelo más grande.")

    page("7. Reproducción, pruebas y siguientes pasos")
    p(f"Equipo: {escape(audit.get('gpu', 'CPU'))}. PyTorch {escape(audit['torch'])}. "
      f"Extracción completa: {extraction['clips']} clips en {extraction['elapsed_seconds'] / 60:.2f} min "
      "(tiempo de extracción e inferencia; excluye descarga de pesos y decodificación inicial de audio). "
      f"Generación de las cinco variantes: {run['generation_seconds']:.2f} s.")
    p("Revisiones de pesos", "SubES")
    for name, item in models.items():
        p(f"{escape(item['repo'])}<br/>{item['revision']}", "SmallES")
    p("Comandos desde la raíz del proyecto", "SubES")
    for command in ["uv sync --extra multimodal --extra report",
        "uv run python scripts/prepare_multimodal_models.py",
        "uv run python -m mtah_2027.multimodal_features extract --batch-size 4",
        "uv run python -m mtah_2027.multimodal generate",
        "uv run python -m mtah_2027.multimodal score --bootstrap 1000",
        "uv run python scripts/check_metric_sensitivity.py",
        "uv run python scripts/build_multimodal_report.py"]:
        p(escape(command), "CodeES")
    p("El informe se regenera desde los JSON medidos. Los pesos, cachés y CSV están en "
      "out/multimodal. Los hashes SHA256 de cada entrega y la configuración quedan en run.json. "
      "Los detalles de instalación CUDA y del entorno separado están en docs/MULTIMODAL.md.", "SmallES")
    p("Pruebas realizadas", "SubES")
    p("Inferencia corta de 8 segundos; extracción completa; cuatro pruebas unitarias de "
      "estados/máscara/lectura; validación oficial de longitud, frames y etiquetas de los cinco "
      "CSV; bootstrap oficial de 1.000 réplicas; comparación de hashes al regenerar. "
      "Las limitaciones del detector acústico y del profesor automático permanecen abiertas.")

    page("8. Cómo avanzar hacia un resultado mayor")
    p("1. Conseguir validación independiente", "SubES")
    p("Obtener otros partidos con tracking/vídeo/audio y etiquetas permitidas. Separar por "
      "partido entrenamiento, validación y test; nunca repartir frames vecinos al azar. "
      "Seleccionar parámetros y arquitectura usando spellF1 en esa validación externa.")
    p("2. Mejorar el profesor automático", "SubES")
    p("Distinguir balón no observado de balón fuera de juego; modelar recepciones controladas "
      "y pases del mismo equipo; complementar la visibilidad con movimiento y posición respecto "
      "a las líneas. Las pseudoetiquetas poco fiables no se vuelven correctas por entrenar un transformer.")
    p("3. Validar el audio en fútbol", "SubES")
    p("Medir precisión/recall de silbatos arbitrales en otros partidos, distinguir reanudación "
      "de interrupción y usar ventanas ajustadas al dominio. Refinar temporalmente candidatos "
      "acústicos con un detector específico y contrastar con la desaceleración posterior.")
    p("4. Afinar fronteras con contexto temporal", "SubES")
    p("Entrenar una TCN o una cabeza temporal sobre las características, con etiquetas externas "
      "de calidad; aumentar resolución alrededor de candidatos y evaluar fronteras con transF1 "
      "junto al spellF1. Comparar después la utilidad del embedding global, máscara, audio y tracking.")
    p("Referencias primarias", "SubES")
    references = [
        ("VideoMAE y salida de tokens", "https://huggingface.co/docs/transformers/model_doc/videomae"),
        ("AST AudioSet y checkpoint", "https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593"),
        ("Preprocesamiento AST", "https://huggingface.co/docs/transformers/model_doc/audio-spectrogram-transformer"),
        ("Reglas del hackathon", "https://github.com/metrica-sports/more-than-a-hack-2027/blob/main/RULES.md"),
        ("Evaluación oficial", "https://github.com/metrica-sports/more-than-a-hack-2027/blob/main/EVALUATION.md"),
    ]
    for title, url in references:
        p(f'<link href="{url}" color="#007D82">{escape(title)}</link>', "SmallES")

    def footer(canvas, document):
        canvas.setStrokeColor(TEAL)
        canvas.line(1.8*cm, 1.5*cm, 19.2*cm, 1.5*cm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(NAVY)
        canvas.drawString(1.8*cm, 1.05*cm, "MTAH 2027 | Experimento local | 27-10-2026")
        canvas.drawRightString(19.2*cm, 1.05*cm, str(document.page))

    output = DEST / "informe_multimodal.pdf"
    doc = SimpleDocTemplate(str(output), pagesize=(21*cm, 29.7*cm),
        leftMargin=1.8*cm, rightMargin=1.8*cm, topMargin=1.6*cm, bottomMargin=2*cm,
        title="Tracking, vídeo y silbatos: experimento multimodal", author="MTAH-2027")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(output)


if __name__ == "__main__":
    main()
