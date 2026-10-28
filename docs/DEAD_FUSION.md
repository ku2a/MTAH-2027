# Fusión de Motion + PathCRF con un especialista de D

Implementación: `src/mtah_2027/dead_fusion.py`. Adapta las ideas de exp-019,
exp-020 y exp-021 de las notas del compañero. Sus scripts originales no están
en este checkout, por lo que no es una reproducción exacta de v3.

## Qué se conserva

Los pesos de ControlNet, la mezcla de PathCRF y los CSV de `out/motion` permanecen
intactos. Cuando tanto el resultado anterior como el nuevo indican juego vivo,
se conserva exactamente H o A del resultado anterior. Esto no garantiza que sus
F1 se mantengan: convertir un H/A correcto en D sería un error. Por eso se mide
también la precisión de D y el F1 de ambos equipos.

## Especialista sin balón

Se extraen 450 características a 5 Hz exclusivamente de jugadores: distribución
de velocidades, proporciones de jugadores lentos, velocidad del equipo más
lento/rápido, sincronía de direcciones, dispersión, desplazamiento colectivo y
ocupación de zonas próximas a líneas y áreas. Se añaden medias pasadas, futuras
y centradas, y cambios futuro–pasado, a 1, 2, 4, 8, 16 y 32 segundos.

Las velocidades usan Savitzky–Golay sobre posiciones, ignorando ausencias,
saltos implausibles y cambios de parte. Las detecciones del mismo equipo a menos
de 40 cm se deduplican. No hay features de balón: su ausencia en Metrica se
correlaciona mucho con D y no es una señal fiable para transferir al reto.

XGBoost usa 400 árboles de profundidad 5. Se entrena con Metrica 1/2 en cuatro
vistas por partido: limpia, recortada como una cámara, y dos corrupciones de
posiciones/visibilidad. La vista de cámara mantiene los jugadores cercanos al
centro del encuadre durante bloques de 10 s. El número de jugadores se toma de
la visibilidad automática del reto, sin etiquetas humanas.

## Fusión y selección

Se comparan mezclas de probabilidades de D en escala logit y dos modos
conservadores: rescatar episodios adicionales o ampliar solamente parones
existentes. El decodificador vivo/muerto exige 4 s de D, con duración media
prevista de 15 s y un parón/minuto como prior. La evidencia de equipo no compite
con la evidencia de D. Es una descomposición en dos decisiones, no una copia
literal del HMM conjunto del compañero.

El modo de ampliación requiere un parón anterior dentro de 5 s del episodio
propuesto; no puede crear parones aislados ni cruzar partes. Si se recupera juego
vivo donde antes había D, un Viterbi H/A usa las probabilidades del modelo actual.

Se valida en Metrica 3 con la misma referencia Motion entrenada solo en 1/2.
Las tres vistas de validación son el mismo partido: no son tres pruebas
independientes. Se exige aumentar el recall de D sin bajar la media de spellF1,
macroF1, F1 H, F1 A ni precisión D. Entre las variantes elegibles se maximiza
recall D. Si ninguna cumple, se conserva el resultado original. Después se
reentrena el especialista con los tres partidos externos.

El GT público se reserva para una comprobación final, después de congelar
configuración y generar CSV. No se utiliza para entrenar ni seleccionar.

## Reproducir

Desde la raíz, con el entorno ya usado para Motion:

```powershell
.venv-multimodal\Scripts\python.exe -m mtah_2027.dead_fusion prepare
.venv-multimodal\Scripts\python.exe -m mtah_2027.dead_fusion train
.venv-multimodal\Scripts\python.exe -m mtah_2027.dead_fusion predict
.venv-multimodal\Scripts\python.exe scripts/verify_dead_fusion.py
```

Requiere los datos externos y los artefactos existentes de `out/motion` y
`out/structured`, especialmente la predicción de validación de ControlNet y
PathCRF en Metrica 3. No descarga modelos ni modifica pesos anteriores. Para
regenerar solamente el CSV con pesos ya entrenados basta `predict`.

Salida: `out/dead_fusion/results/dead_fused.csv`. Referencia copiada:
`out/dead_fusion/results/motion_reference.csv`. Parámetros, búsquedas y métricas
externas: `out/dead_fusion/selection.json`. Verificación de regeneración exacta:
`out/dead_fusion/verification.json`.

```powershell
.venv-multimodal\Scripts\python.exe ..\more-than-a-hack-2027\evaluation\validate_submission.py out\dead_fusion\results\dead_fused.csv
.venv-multimodal\Scripts\python.exe ..\more-than-a-hack-2027\evaluation\run_evaluation.py --results out\dead_fusion\results --out out\dead_fusion\evaluation
```

Las notas del experimento y resultados están en
`docs/notes/experiments/exp-023-motion-dead-fusion.md`.

## Resultado congelado (2026-10-28)

Se seleccionó **rescate de D** con evidencia del especialista equivalente a
umbral local 0,975, antes de aplicar el HSMM. Conserva todos los D anteriores y
añade episodios de confianza alta. No se seleccionó la sustitución completa ni
la variante de solo extensión. Cambia 3.833 frames hacia D, sin intercambios H/A.

En la ventana pública: recall D **0,3397→0,4820**, F1 D **0,4931→0,6213**,
spellF1 **0,6667→0,6872**, macroF1 **0,7401→0,7893**, F1 H **0,8697→0,8826**
y F1 A **0,8576→0,8640**. Hay costes: precisión D **0,8991→0,8741**, recall H
**0,9548→0,9415** y fragmentación **1,1905→1,2381**. No se afirma que todas las
métricas mejoren ni que la ventana de 17 posesiones represente todo el partido.

32 tests pasan; el validador oficial acepta las 199.319 filas y la repetición de
inferencia produce exactamente el mismo archivo. La referencia no se modifica.
