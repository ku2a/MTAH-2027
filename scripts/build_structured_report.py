"""Build a measured Spanish report from the structured experiment manifests."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"out/structured"


def main():
    read=lambda p:json.loads(p.read_text(encoding="utf-8"))
    selection=read(BASE/"selection.json")
    manifest=read(BASE/"prediction_manifest.json")
    audit=read(BASE/"graph_target.json")
    video=read(BASE/"video_manifest.json")
    focused=read(BASE/"video_focused_manifest.json")
    verification=read(BASE/"verification.json")
    names={"previous_control":"ControlNet anterior","graph_only":"PathCRF H/A + D anterior",
           "graph_selected":"Mezcla elegida externamente","graph_video":"Mezcla + T-DEED"}
    reports={k:read(BASE/"evaluation/reports"/f"{k}.json") for k in names}
    styles=getSampleStyleSheet()
    navy=colors.HexColor("#15324B");teal=colors.HexColor("#087C83")
    styles.add(ParagraphStyle(name="TitleES",fontName="Helvetica-Bold",fontSize=27,leading=32,textColor=navy,spaceAfter=20))
    styles.add(ParagraphStyle(name="HeadES",fontName="Helvetica-Bold",fontSize=18,leading=23,textColor=navy,spaceAfter=15))
    styles.add(ParagraphStyle(name="BodyES",fontName="Helvetica",fontSize=10.5,leading=15.5,spaceAfter=11,textColor=navy))
    styles.add(ParagraphStyle(name="SmallES",parent=styles["BodyES"],fontSize=8.5,leading=12,spaceAfter=5))
    styles.add(ParagraphStyle(name="CodeES",fontName="Courier",fontSize=7.6,leading=11,spaceAfter=9))
    flow=[]
    def p(text,style="BodyES"):
        flow.append(Paragraph(text,styles[style]))
    def page(title):
        flow.append(PageBreak());p(title,"HeadES")
    def table(rows,widths):
        t=Table([[Paragraph(str(cell),styles["SmallES"]) for cell in row] for row in rows],colWidths=widths,repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#EAF2F5")),
            ("VALIGN",(0,0),(-1,-1),"TOP"),("LINEBELOW",(0,0),(-1,0),1,teal),
            ("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7)]))
        flow.append(t);flow.append(Spacer(1,14))
    p("EXPERIMENTO | 27-28 OCTUBRE 2026","SmallES")
    p("Posesión con PathCRF<br/>y eventos de T-DEED","TitleES")
    p("Implementación local, adaptación del tracking y comparación reproducible.")
    chosen=reports["graph_selected"];old=reports["previous_control"];fused=reports["graph_video"]
    p(f"<b>Mezcla elegida externamente: {chosen['spell_f1_mean']:.4f} spellF1 público.</b> "
      f"La referencia obtiene {old['spell_f1_mean']:.4f}; la variante visual obtiene {fused['spell_f1_mean']:.4f}.")
    rows=[["Variante","spellF1","macroF1","transF1"]]
    for key,name in names.items():
        r=reports[key]
        rows.append([name,f"{r['spell_f1_mean']:.4f}",f"{r['macro_f1']:.4f}",f"{r['transitions']['25']['f1']:.4f}"])
    table(rows,[8*cm,2.6*cm,2.6*cm,2.6*cm])
    p("Estas cifras corresponden exclusivamente a 7.500 frames públicos y 17 posesiones. "
      "Los resultados de validación externa se presentan en la página siguiente. "
      "No se elige la variante ganadora ni se retocan sus parámetros usando esta tabla.")
    p("La variante con mayor peso de PathCRF alcanza 0,5846 en la ventana pública, "
      "pero empeoró la validación externa. Por eso se conserva como experimento y no "
      "sustituye automáticamente la mezcla elegida. T-DEED no cambia las etiquetas "
      "del tramo público; modifica 135 frames en el resto del partido.")
    p(f"Intervalo bootstrap 5-95 del spellF1 de la mezcla elegida: "
      f"{chosen['spell_bootstrap_low']:.4f}-{chosen['spell_bootstrap_high']:.4f}. "
      "La incertidumbre es grande; diferencias pequeñas no acreditan una mejora general.")
    achieved=max(r["spell_f1_mean"] for r in reports.values())>=.75
    p("<b>Objetivo de 0,75:</b> "+("alguna variante lo alcanza en esta ventana pública; falta validación independiente." if achieved else
      "no alcanzado en esta prueba. No hay evidencia que permita prometer 0,9 en el partido completo."))

    page("1. Qué cambia en el tracking")
    p("El tracking contiene fragmentos de seguimiento, no 22 identidades perfectas. "
      "El adaptador asocia detecciones del mismo equipo por distancia, velocidad y continuidad "
      "del identificador. La asignación húngara evita asignar dos detecciones a la misma trayectoria.")
    p("Se crean 11 trayectorias por equipo. Los huecos de hasta dos segundos se interpolan; "
      "los más largos mantienen la última posición. Las velocidades se suavizan y se limitan "
      "para que un salto de identidad no parezca un sprint imposible. "
      f"Cobertura observada en los bloques activos: {audit['active_observation_fraction']:.1%}.")
    p("PathCRF utiliza Set Attention para representar cómo se relacionan los jugadores y un "
      "CRF para elegir una secuencia coherente: un jugador controla, pasa y otro recibe. "
      "Se utilizan los pesos publicados del experimento 140, con 3.431.031 parámetros. "
      "No se entrena PathCRF con el partido del reto.")
    p("El modelo se ejecuta a 5 Hz en ventanas de 10 segundos solapadas. Los votos se agregan "
      "por equipo. La coherencia del CRF es local a cada ventana; el decodificador final "
      "semi-Markov estabiliza la secuencia completa. El detector de D sigue siendo ControlNet.")
    rows=[["Peso PathCRF","spellF1 externo medio"]]
    rows += [[str(c["graph_weight"]),f"{c['external_spell_f1']:.4f}"] for c in selection["candidates"]]
    table(rows,[8*cm,7.8*cm])
    p("Se elige 0,25 en el partido Metrica 3, con tracking limpio y dos versiones degradadas. "
      "Para esa selección, ControlNet solo conoce Metrica 1 y 2. PathCRF fue entrenado con "
      "Sportec. El conjunto de selección no es un test independiente; la mejora externa "
      "es pequeña. Al aplicar la mezcla, su peso se reduce cuando faltan jugadores.")

    page("2. Qué aporta el vídeo")
    p("T-DEED es un detector de eventos de fútbol con pesos SoccerNetBall. Se usa su "
      "checkpoint challenge2 y se cargan todos sus parámetros originales, incluido el "
      "extractor visual. Es un modelo especializado, distinto del VideoMAE genérico anterior.")
    p("El primer pase recorre todo el vídeo a 398x224, con un frame de cada dos. La confianza "
      "era baja, así que se ejecutó una segunda pasada a 796x448 alrededor de posibles "
      "paradas detectadas automáticamente por tracking, ControlNet y Smart Tagging. "
      f"Esa segunda pasada contiene {focused['windows']} ventanas. No se seleccionaron a mano.")
    p("Cada ventana contiene 100 imágenes, equivalentes a 8 segundos. Se aplica la corrección "
      "temporal predicha por T-DEED y se convierte la posición del evento al frame táctico "
      "original. La salida de mayor resolución prevalece donde está disponible.")
    p("La fusión visual exige un OUT con puntuación de al menos 0,5 y una acción posterior "
      "con balón entre 0,5 y 45 segundos después. Refuerza D en ese intervalo. Los saques "
      "de banda y faltas aportan evidencia local de reanudación. No cambia directamente "
      "qué equipo tiene el balón ni usa sonido en esta versión.")
    table([["Evidencia visual","Cantidad"],
           ["Eventos que superan el umbral",manifest["video_events"]],
           ["Paradas delimitadas por dos eventos",manifest["video_bracketed_stoppages"]],
           ["Primer pase, tiempo de inferencia",f"{video['seconds']/60:.1f} min"],
           ["Pasada de resolución original",f"{focused['seconds']/60:.1f} min"]],[10*cm,5.8*cm])
    p("<b>Límite:</b> la fusión visual es una ablación exploratoria prefijada. No se dispone "
      "en este experimento de vídeo externo anotado con el que seleccionar sus parámetros. "
      "La cámara táctica difiere del dominio de entrenamiento y la confianza del detector "
      "no demuestra por sí sola que sus eventos sean correctos.")

    page("3. Archivos, comprobaciones y reproducción")
    table([["Archivo","Función"],
           ["src/mtah_2027/possession_graph.py","Asociación de tracklets, características y PathCRF"],
           ["src/mtah_2027/football_video.py","T-DEED local, cachés y verificación de resolución"],
           ["src/mtah_2027/structured_possession.py","Selección externa, fusión y generación de CSV"],
           ["scripts/prepare_structured_models.py","Descargas fijadas y verificación SHA-256"],
           ["scripts/verify_structured.py","Regeneración y validación de artefactos"],
           ["docs/STRUCTURED.md","Comandos completos y limitaciones"]],[9*cm,6.8*cm])
    p(f"Verificación: {verification['unit_tests']} pruebas unitarias, CSV de 199.319 filas, "
      "probabilidades normalizadas y regeneración exacta desde las cachés. "
      "Se comprueba también la repetición de inferencia de ventanas de PathCRF y T-DEED. "
      "La entrega original y la referencia anterior se conservan.")
    p("En este equipo, después de preparar las cachés:")
    p(escape(".venv-multimodal/Scripts/python.exe -m mtah_2027.structured_possession predict"),"CodeES")
    p("Salidas: out/structured/results/graph_selected.csv y graph_video.csv. "
      "La primera usa el peso elegido externamente; la segunda añade la hipótesis visual.")
    p("Los vídeos y el tracking se procesan localmente. No se suben extractos a servicios. "
      "Los repositorios de los modelos se fijan a revisiones concretas y sus pesos se "
      "verifican por SHA-256. El GT público solo se lee en el evaluador separado.")
    p('<b>Fuentes:</b><br/><link href="https://github.com/hyunsungkim-ds/pathcrf">PathCRF: código y pesos (MPL-2.0)</link><br/>'
      '<link href="https://arxiv.org/abs/2602.12080">PathCRF: artículo KDD 2026</link><br/>'
      '<link href="https://github.com/arturxe2/T-DEED">T-DEED: código y checkpoints (GPL-3.0)</link><br/>'
      '<link href="https://github.com/metrica-sports/sample-data">Metrica Sports: datos externos</link>',"SmallES")
    output=ROOT/"output/pdf/informe_pathcrf_tdeed.pdf"
    output.parent.mkdir(parents=True,exist_ok=True)
    def footer(canvas,doc):
        canvas.setFont("Helvetica",8);canvas.setFillColor(navy)
        canvas.drawString(2*cm,1.1*cm,"MTAH 2027 | Experimento reproducible | 28-10-2026")
        canvas.drawRightString(19*cm,1.1*cm,str(doc.page))
    SimpleDocTemplate(str(output),pagesize=(21*cm,29.7*cm),rightMargin=2*cm,leftMargin=2*cm,
                      topMargin=1.8*cm,bottomMargin=1.8*cm).build(flow,onFirstPage=footer,onLaterPages=footer)
    print(output)


if __name__=="__main__":
    main()
