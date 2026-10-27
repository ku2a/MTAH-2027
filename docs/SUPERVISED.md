# Posesión supervisada: MS-TCN + XGBoost

Esta versión aprende directamente de tracking y eventos de **otros partidos**.
No usa el ground truth del reto para entrenar, elegir modelos, épocas o parámetros.
La selección se escribe en `out/supervised/selection.json` antes de generar y puntuar
las entregas del partido BAR-ATH.

## Resultado medido el 27 de octubre de 2026

| Método | spellF1 público | macroF1 | transF1 (+/-25) |
| --- | ---: | ---: | ---: |
| Referencia anterior | 0.3805 | 0.6542 | 0.1250 |
| XGBoost supervisado | 0.3733 | 0.6835 | 0.2703 |
| MS-TCN seleccionada externamente | **0.5059** | **0.7042** | 0.2500 |
| Ensemble 50/50 | 0.4333 | 0.6990 | 0.3256 |
| MS-TCN + fases en oclusión | 0.5059 | 0.7042 | 0.2500 |

La MS-TCN fue elegida **antes** de puntuar el reto: en el segundo partido externo
obtuvo spellF1 0.7380 con tracking limpio y 0.5027 / 0.5188 con huecos largos,
media 0.5865. Se eligieron 22 épocas, penalización 5 y cabeza de fronteras activa.
Se reentrenó después con los dos partidos externos (286.164 frames en total).
La búsqueda, selección y reentrenamiento final tardaron 148 segundos en la prueba.

La diferencia pública frente a la referencia es +0.1254 de spellF1. No se alcanzó
el objetivo de 0.75. El bootstrap 5-95 del modelo elegido es 0.3412-0.6706; la
muestra solo tiene 17 posesiones y no acredita el rendimiento del partido completo.
La integración de fases no cambió ninguna etiqueta del CSV completo. No se eligió
un modelo ni se ajustaron parámetros usando estos scores públicos.

Las seis entregas tienen 199.319 filas. Se verificó la regeneración exacta de los
CSV desde los pesos guardados, las ocho pruebas unitarias y la conservación de
`out/submission.csv`. Informe: `output/pdf/informe_posesion_supervisada.pdf`.

## Qué cambia

- Red temporal de dos etapas, con cinco bloques residuales dilatados por etapa.
  Tiene 568.232 parámetros entrenables y una cabeza de detección de fronteras.
- XGBoost supervisado como competidor, y un ensemble de ambos.
- 51 características geométricas/temporales: distancias de cada equipo, movimiento,
  evidencia de contacto, último equipo con control, visibilidad y límites del campo.
- No depende de embeddings visuales genéricos ni del detector de audio del prototipo.
- Agregación por equipo sin identidades de jugador: las columnas son invariantes al
  orden de los slots. Aumentación intercambiando H/A y predicción simétrica.
- Datos externos con tres vistas: limpia y dos versiones con huecos de balón tomados
  del patrón automático de visibilidad del reto, desplazado aleatoriamente sin usar
  etiquetas. Los huecos tienen mediana 10,72 s y falta el balón en el 40,69% de frames
  de los bloques publicados. Se añade un 12% de pérdidas de jugadores y ruido espacial.
- Decodificación Viterbi con penalización y uso de fronteras elegidos exclusivamente
  en la validación externa. La red es offline: usa contexto anterior y posterior.
- Una integración predefinida usa BUILD UP, PROGRESSION, ATTACKING TRANSITION y
  CREATING CHANCES solo con balón invisible, con un factor máximo de cuatro sobre
  las odds H/A, sin alterar P(D). No se usan fases defensivas ni se fuerza una etiqueta.

## Supervisión y limitaciones

Fuente: [Metrica Sports sample-data](https://github.com/metrica-sports/sample-data),
partidos anónimos 1 y 2, revisión `e706dd506b360d69d9d123d5b8026e7294b13996`.
Se reconoce a Metrica Sports como proveedor. Tracking y eventos están sincronizados.

Las etiquetas se derivan algorítmicamente de los eventos: equipo del pase, recepción,
recuperación o saque; balón parado desde el final de BALL OUT/SHOT OUT/GOAL y las
faltas/interrupciones, hasta la reanudación. Un CHALLENGE contrario no cambia por sí
solo el propietario. Se mantienen X en intervalos sin anotación disponible.

Esto proporciona supervisión de partidos distintos, pero **no es ground truth de
posesión corregida frame a frame**. La definición de control de estos eventos puede
diferir de la del reto, y los límites temporales derivados pueden tener errores.

Partido 1: entrenamiento. Partido 2: selección de modelo, época y decodificador.
La métrica es spellF1 media de las tres vistas del partido 2. Tras fijar la selección,
se reentrena con ambos partidos. La puntuación de validación se obtuvo antes de ese
reentrenamiento. No hay un tercer partido de test independiente: no se presenta
la validación seleccionada como una estimación insesgada de generalización.

## Ejecutar con uv

```powershell
uv sync --extra supervised --extra report
uv run python scripts/prepare_possession_data.py
uv run python -m mtah_2027.possession_features
uv run python -m mtah_2027.possession_models train
uv run python -m mtah_2027.possession_models predict
uv run python ..\more-than-a-hack-2027\evaluation\run_evaluation.py --results out\supervised\results --out out\supervised\evaluation --bootstrap 1000
uv run python scripts/build_supervised_report.py
```

Para usar el entorno de pruebas ya creado, sustituir `uv run python` por
`.venv-multimodal/Scripts/python.exe`. Para CUDA en este equipo se instaló PyTorch
2.11.0+cu128 desde el índice oficial de PyTorch. El entorno `.venv` original no se
ha reemplazado.

## Artefactos

- `out/supervised/external/`: datos públicos originales y hashes de cada descarga.
- `game1_features.npz`, `game2_features.npz`: entradas de entrenamiento y validación.
- `selection.json`: búsqueda externa, historial, arquitectura, selección y tiempos.
- `tcn.pt`, `xgboost.json`, `normalization.npz`: modelos finales y normalización.
- `prediction_manifest.json`: hashes de los CSV y modelo elegido antes de puntuar.
- `results/external_selected.csv`: entrega del modelo elegido en validación externa.
- `results/supervised_integrated.csv`: ese modelo más la pista automática en oclusiones;
  la integración no dispone de fases externas equivalentes para validación y se declara aparte.
- `results/supervised_*.csv`: ablaciones predefinidas, sin selección por GT público.
- `evaluation/`: salida del evaluador oficial, con bootstrap.

Los artefactos quedan ignorados por Git. La entrega anterior no se sobrescribe.
El código puede reconstruir las entradas y entrenar con las revisiones y semillas
fijadas. Se fuerza ejecución determinista de PyTorch en el entorno de pruebas.

## Pruebas

```powershell
uv run python -m unittest discover -s tests -v
```

Se comprueba invariancia al orden de jugadores, simetría H/A, uso correcto del frame
final de una salida del balón y separación entre mitades, además de las pruebas del
prototipo. El evaluador oficial comprueba las 199.319 filas de las nuevas entregas.

## Fundamentación

La elección de una red temporal para tracking tiene respaldo en el trabajo de
Borghesi et al., *Using Temporal Convolutional Networks to estimate ball possession
in soccer games*, ESWA 223 (2023), DOI 10.1016/j.eswa.2023.119780.
Esta implementación es propia: no reutiliza sus pesos ni sus datos confidenciales.
La accuracy publicada en ese trabajo no equivale al spellF1 de este hackathon.
