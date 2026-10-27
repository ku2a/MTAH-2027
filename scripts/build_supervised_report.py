"""Measured report for the second, externally supervised experiment."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "out" / "supervised"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    selected = read(BASE / "selection.json")
    inputs = read(BASE / "features_manifest.json")
    source = read(BASE / "external" / "manifest.json")
    prediction = read(BASE / "prediction_manifest.json")
    names = {"baseline_preserved": "Referencia anterior", "supervised_xgb": "XGBoost supervisado",
             "supervised_tcn": "MS-TCN supervisada", "supervised_ensemble": "Ensemble 50/50",
             "supervised_integrated": "Modelo + fases en oclusión"}
    reports = {k: read(BASE / "evaluation" / "reports" / f"{k}.json") for k in names}
    result = read(BASE / "evaluation" / "reports" / "external_selected.json")
    chosen = selected["selected"]
    temp = ROOT / "tmp" / "pdfs" / "supervised"
    temp.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 3))
    x = np.arange(len(names))
    values = [reports[k]["spell_f1_mean"] for k in names]
    lows = [reports[k]["spell_bootstrap_low"] for k in names]
    highs = [reports[k]["spell_bootstrap_high"] for k in names]
    ax.bar(x, values, color=["#71899C"] + ["#007D82"] * (len(names)-1))
    ax.vlines(x, lows, highs, color="#102B46")
    ax.axhline(.75, linestyle="--", color="#C87329", label="Objetivo 0,75")
    ax.set_xticks(x, [name.replace(" supervisad", "\nsupervisad").replace(" + ", "\n+ ") for name in names.values()], fontsize=7)
    ax.set_ylabel("spellF1 público")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    figure = temp / "scores.png"
    fig.savefig(figure, dpi=170)
    plt.close(fig)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleES", fontSize=28, leading=33, fontName="Helvetica-Bold", textColor=colors.HexColor("#102B46"), spaceAfter=18))
    styles.add(ParagraphStyle(name="HeadingES", fontSize=19, leading=24, fontName="Helvetica-Bold", textColor=colors.HexColor("#102B46"), spaceAfter=16))
    styles.add(ParagraphStyle(name="BodyES", fontSize=10.5, leading=15.5, fontName="Helvetica", spaceAfter=12, textColor=colors.HexColor("#263D50")))
    styles.add(ParagraphStyle(name="SmallES", parent=styles["BodyES"], fontSize=8.5, leading=12, spaceAfter=8))
    styles.add(ParagraphStyle(name="SubES", fontSize=12, leading=16, fontName="Helvetica-Bold", textColor=colors.HexColor("#007D82"), spaceBefore=8, spaceAfter=8))
    styles.add(ParagraphStyle(name="CodeES", fontSize=8, leading=12, fontName="Courier", backColor=colors.HexColor("#EEF5F7"), borderPadding=6, spaceAfter=9))
    flow = []

    def p(text, style="BodyES"):
        flow.append(Paragraph(text, styles[style]))

    def page(title):
        flow.append(PageBreak())
        p(title, "HeadingES")

    def table(rows, widths):
        cells = [[Paragraph(str(c), styles["SmallES"]) for c in row] for row in rows]
        item = Table(cells, colWidths=widths, repeatRows=1)
        item.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEF5F7")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("LINEBELOW", (0, 0), (-1, 0), 1, colors.HexColor("#007D82")),
            ("LINEBELOW", (0, 1), (-1, -1), .3, colors.HexColor("#D8E3EB"))]))
        flow.append(item)
        flow.append(Spacer(1, 10))

    p("SEGUNDA ITERACIÓN | 27 OCT 2026", "SubES")
    p("Una red temporal<br/>entrenada para posesión", "TitleES")
    p("MS-TCN de dos etapas + XGBoost | Entrenamiento y selección en otros partidos")
    p(f"Modelo elegido antes de puntuar el reto: <b>{chosen['kind'].upper()}</b>. "
      f"Validación externa: <b>{chosen['decoder']['spell_f1_mean']:.4f}</b> de spellF1 media "
      "entre una vista limpia y dos con pérdidas simuladas de detección.")
    target_status = "alcanzado en la ventana pública" if result["spell_f1_mean"] >= .75 else "no alcanzado"
    p(f"<b>Resultado del modelo elegido en el reto: {result['spell_f1_mean']:.4f} spellF1.</b> "
      f"Objetivo de 0,75: {target_status}. La referencia anterior obtiene "
      f"{reports['baseline_preserved']['spell_f1_mean']:.4f}. Los resultados externos y los del "
      "reto se presentan separados: no son intercambiables.")
    flow.append(Image(str(figure), width=17*cm, height=6*cm))
    p("Evaluador oficial y bootstrap 5-95 de 1.000 réplicas (intervalo del 90%). "
      "La ventana pública contiene 17 posesiones. Las variantes no se han elegido ni "
      "ajustado usando su puntuación pública.", "SmallES")
    p("Qué se entregó", "SubES")
    p("Extracción de características de control; red temporal con cabeza de fronteras; modelo "
      "de árboles; entrenamiento externo; selección independiente del reto; modelos guardados; "
      "CSV completos, hashes y comandos de reproducción. La entrega previa permanece intacta.")

    page("1. Datos y supervisión")
    p("La primera versión aprendía a reproducir pseudoetiquetas del mismo algoritmo débil y "
      "mezclaba representaciones visuales genéricas. Esta versión se entrena con tracking y "
      "eventos sincronizados de dos encuentros anónimos publicados por Metrica Sports.")
    table([["Partido externo", "Frames", "Uso antes de reentrenar"],
           ["Sample Game 1", str(inputs["1"]["frames"]), "Entrenamiento"],
           ["Sample Game 2", str(inputs["2"]["frames"]), "Validación de modelos, época y decodificador"]],
          [5*cm, 3*cm, 9*cm])
    p("Las etiquetas se derivan de los eventos externos: el equipo de pases, recuperaciones, "
      "saques y tiros da evidencia de posesión. Un duelo contrario no cambia por sí solo el "
      "equipo. BALL OUT y tiros fuera/gol inician D en su frame final; faltas e interrupciones "
      "también inician D. El siguiente evento de control o saque permite reanudar. Se mantienen "
      "X donde no hay información al comienzo de un periodo.")
    p("Límite de estas etiquetas", "SubES")
    p("Son etiquetas derivadas de eventos de otros partidos, no posesión corregida a mano "
      "frame a frame. Los tiempos y la definición de control pueden diferir de los del reto. "
      "No se descargan ni usan datos humanos del encuentro BAR-ATH para entrenar.")
    p("Los organizadores permiten etiquetas humanas de otros encuentros. Los datos externos "
      "permanecen en out/supervised/external con su procedencia, revisión y hash; el código "
      "puede reconstruirlos. Se reconoce a Metrica Sports como proveedor de los datos.")
    p(f"Revisión fijada del repositorio: {source['revision']}", "SmallES")

    page("2. Qué aprende el modelo")
    p(f"La entrada son {selected['feature_count']} características por instante a 5 Hz, calculadas desde el tracking a "
      "25 Hz. No se utilizan nombres ni identidades persistentes de jugadores, porque los "
      "slots del tracking del reto cambian y se fragmentan.")
    table([["Grupo", "Cantidad", "Señal"],
           ["Geometría y movimiento por equipo", "28", "Distancias al balón, dirección, velocidades, densidad, visibilidad, centroide y dispersión"],
           ["Contacto y memoria de control", "4", "Proximidad de cada equipo y último control geométrico confiable"],
           ["Contexto a 0,4 / 1 / 2 segundos", "12", "Evidencia temporal de contacto y control"],
           ["Estado del balón", "7", "Visibilidad, tiempo sin verlo, velocidad, posición, cercanía a líneas"]],
          [5.3*cm, 2*cm, 9.7*cm])
    p("El orden de los jugadores no altera las características de equipo. Intercambiar H/A "
      "intercambia columnas equivalentes y etiquetas. Se aplica ese intercambio tanto durante "
      "el entrenamiento como en la predicción simétrica, reduciendo sesgos hacia un equipo.")
    p("Adaptación a tracking imperfecto", "SubES")
    gap = inputs["unlabelled_gap_profile"]
    p(f"Se crean dos vistas adicionales usando el patrón de visibilidad automático del reto, "
      f"desplazado aleatoriamente: falta el balón en {gap['fraction_missing']*100:.2f}% de frames "
      f"de los bloques publicados y la mediana de duración de los huecos es "
      f"{gap['duration_quantiles_50_90_95_99_seconds'][0]:.2f} s. No se usan etiquetas de posesión "
      "del reto. Se añade un 12% de pérdidas de jugadores y ruido de posición de 0,2 metros. "
      "La pérdida de observación no cambia la etiqueta externa.")
    p("Esta simulación no reproduce todos los errores reales: errores de homografía, cambios "
      "de identidad y oclusiones largas pueden seguir produciendo un cambio de dominio.")

    page("3. Red temporal y selección externa")
    p(f"La red tiene <b>{selected['tcn_parameters']:,}</b> parámetros entrenables. Cada una de "
      "sus dos etapas contiene cinco bloques residuales con convoluciones de tamaño 3 y "
      "dilataciones 1, 2, 4, 8 y 16; ancho de 96 canales, LayerNorm y dropout de 0,15.")
    p("La primera etapa estima H/A/D. La segunda recibe esas probabilidades junto con las "
      "características originales y refina la segmentación. Una cabeza adicional estima "
      "fronteras de estado. El contexto teórico total es de unos 50 segundos; es un modelo offline.")
    p("Entrenamiento: entropía cruzada ponderada, supervisión de ambas etapas, pérdida de "
      "fronteras y regularización temporal dentro de segmentos. AdamW, tasa inicial 0,0005, "
      "48 pasos por época, 12 secuencias de 384 muestras por paso, semilla 42 y ejecución "
      "determinista de PyTorch. La época se elige usando solo el partido externo 2.")
    rows = [["Candidato", "spellF1 externo medio", "macroF1 externo medio"]]
    for candidate in selected["candidates"]:
        name = candidate["kind"] + (f" depth={candidate['depth']}" if "depth" in candidate else "")
        rows.append([name, f"{candidate['decoder']['spell_f1_mean']:.4f}",
                     f"{candidate['decoder']['macro_f1']:.4f}"])
    table(rows, [6*cm, 5.5*cm, 5.5*cm])
    p(f"Se eligió {chosen['kind']} con penalización temporal {chosen['decoder']['penalty']} "
      f"y cabeza de fronteras {'activada' if chosen['decoder']['use_boundary'] else 'desactivada'}. "
      f"Épocas de la red final: {selected['tcn_epochs']}. Después de fijar la selección, "
      "los modelos se reentrenan con ambos partidos externos.")
    p("XGBoost compara profundidades 3 y 5, con 450 árboles, regularización y aumento H/A. "
      "El ensemble promedia 50/50 ambas probabilidades. Viterbi selecciona la secuencia H/A/D; "
      "la cabeza de fronteras puede reducir la penalización de cambio.", "SmallES")
    p("La variante integrada añade una pista de fases ofensivas automáticas solo cuando "
      "el balón no es visible, con un factor máximo de cuatro en las odds H/A y sin modificar "
      "P(D). Se declara como una ablación aparte: no hay fases externas equivalentes para "
      "validar esta integración y no se elige retrospectivamente por el score público.", "SmallES")

    page("4. Resultados del reto")
    rows = [["Variante", "spellF1", "macroF1", "F1 D", "Posesiones"]]
    for key, name in names.items():
        r = reports[key]
        rows.append([name, f"{r['spell_f1_mean']:.4f}", f"{r['macro_f1']:.4f}",
                     f"{r['per_class']['D']['f1']:.4f}", str(r["n_pred_spells"])])
    table(rows, [6*cm, 2.7*cm, 2.7*cm, 2.7*cm, 2.9*cm])
    baseline = reports["baseline_preserved"]
    p(f"El modelo seleccionado antes de evaluar consigue {result['spell_f1_mean']:.4f}: "
      f"diferencia descriptiva de {result['spell_f1_mean']-baseline['spell_f1_mean']:+.4f} "
      "frente a la referencia anterior. No se selecciona retrospectivamente otro candidato "
      "por obtener una puntuación mayor en la ventana pública.")
    identical = (prediction["submissions"]["supervised_integrated"]["sha256"] ==
                 prediction["submissions"]["external_selected"]["sha256"])
    if identical:
        p("La integración de fases en oclusiones no modificó ninguna etiqueta del CSV completo; "
          "su hash es idéntico al de la red seleccionada. No se atribuye a esa integración "
          "la mejora medida frente al baseline.", "SmallES")
    p(f"Bootstrap de spellF1 del seleccionado: {result['spell_bootstrap_low']:.4f} - "
      f"{result['spell_bootstrap_high']:.4f}, percentiles 5-95 con 1.000 réplicas. "
      "La referencia contiene 17 posesiones públicas. Los intervalos reflejan la incertidumbre "
      "de esta muestra, no el rendimiento desconocido del partido completo.")
    p("Cómo interpretar las métricas", "SubES")
    p("spellF1 es la principal: compara posesiones del mismo equipo mediante IoU temporal "
      "y promedia F1 en umbrales 0,3 / 0,4 / 0,5 / 0,6 / 0,7. macroF1 y F1 de D "
      "explican errores por frame. transF1 y latencia describen los límites; el número de "
      "posesiones o una fragmentación baja por sí solos no acreditan precisión.")
    p("La validación externa se usa para elegir modelos, por lo que sus cifras pueden tener "
      "optimismo de selección. No existe un tercer encuentro de test externo independiente. "
      "El score limpio externo no equivale al score del reto ni permite prometer 0,9.")

    page("5. Ejecutar, verificar y continuar")
    p(f"Tiempo de entrenamiento y selección medido: {selected['training_seconds']/60:.2f} minutos. "
      "Los modelos finales, la normalización y los hashes se guardan en out/supervised. "
      "Los seis CSV tienen 199.319 filas y conservan X fuera de los bloques publicados.")
    for command in ["uv sync --extra supervised --extra report",
                    "uv run python scripts/prepare_possession_data.py",
                    "uv run python -m mtah_2027.possession_features",
                    "uv run python -m mtah_2027.possession_models train",
                    "uv run python -m mtah_2027.possession_models predict"]:
        p(escape(command), "CodeES")
    p("La entrega elegida en validación externa es out/supervised/results/external_selected.csv. "
      "La guía docs/SUPERVISED.md contiene los comandos del evaluador oficial y los detalles "
      "del entorno CUDA. El código no necesita los embeddings ni el audio del prototipo anterior.")
    p("Se verifican ocho pruebas unitarias: estados, máscaras, lectura de pipes, independencia "
      "del orden de jugadores, simetría H/A, límites temporales de BALL OUT y separación de "
      "mitades. La regeneración de inferencia se comprueba con los hashes de los CSV.")
    p("Para mejorar la generalización: más partidos externos, un test separado del proceso de "
      "selección y etiquetas de posesión más cercanas a la definición del reto. El objetivo "
      "0,75 requiere una mejora medida del sistema; no se obtiene imponiéndolo como umbral.")
    p("Referencias", "SubES")
    refs = [("Datos externos de Metrica Sports", "https://github.com/metrica-sports/sample-data"),
            ("Borghesi et al. (2023), TCN para posesión", "https://doi.org/10.1016/j.eswa.2023.119780"),
            ("Reglas y evaluación", "https://github.com/metrica-sports/more-than-a-hack-2027")]
    for title, url in refs:
        p(f'<link href="{url}" color="#007D82">{escape(title)}</link>', "SmallES")
    p("La arquitectura es una implementación propia. No utiliza los pesos ni los datos "
      "confidenciales del artículo. Sus cifras de accuracy no son comparables con el spellF1 "
      "del hackathon.", "SmallES")
    destination = ROOT / "output" / "pdf" / "informe_posesion_supervisada.pdf"
    destination.parent.mkdir(parents=True, exist_ok=True)

    def footer(canvas, document):
        canvas.setStrokeColor(colors.HexColor("#007D82"))
        canvas.line(1.8*cm, 1.45*cm, 19.2*cm, 1.45*cm)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(1.8*cm, 1*cm, "MTAH 2027 | Posesión supervisada | 27-10-2026")
        canvas.drawRightString(19.2*cm, 1*cm, str(document.page))

    doc = SimpleDocTemplate(str(destination), pagesize=(21*cm, 29.7*cm),
        leftMargin=1.8*cm, rightMargin=1.8*cm, topMargin=1.6*cm, bottomMargin=2*cm,
        title="Posesión supervisada: MS-TCN y XGBoost", author="MTAH-2027")
    doc.build(flow, onFirstPage=footer, onLaterPages=footer)
    print(destination)


if __name__ == "__main__":
    main()
