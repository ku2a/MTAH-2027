# Experimento local: tracking, VideoMAE y silbatos

La salida de este experimento no sustituye `out/submission.csv`. Las cinco variantes
se escriben en `out/multimodal/results/`. No hay una promesa de alcanzar 0.75 o 0.9:
el evaluador mide el resultado después de generar todos los archivos.

## Resultado medido: 27 de octubre de 2026

Se extrajeron 7.971 clips del vídeo completo en 608,86 segundos usando la RTX 5060.
El evaluador oficial comprobó cinco CSV de 199.319 frames y calculó bootstrap de
1.000 réplicas sobre la ventana pública de 17 posesiones.

| Variante | spellF1 público | F1 de D |
| --- | ---: | ---: |
| Baseline anterior | 0.3805 | 0.4180 |
| Tracking + estados | 0.2875 | 0.4180 |
| Tracking + audio | 0.2875 | 0.4180 |
| Fusión global | 0.2909 | 0.4945 |
| Fusión con máscara | 0.2788 | 0.5752 |

**No se alcanzó 0.75.** En este experimento los transformers no mejoraron la
posesión completa. La rama de H/A también cambia respecto al baseline, por lo
que el descenso no puede atribuirse solo al embedding. Tracking con y sin
refuerzo acústico produjo archivos idénticos; el máximo score Whistle fue 0.0849.
La mejora en F1 de D no compensa el deterioro de H/A y de los intervalos.
Los intervalos bootstrap de spellF1 son amplios y se solapan. No se eligieron
parámetros ni una nueva entrega a partir de la puntuación pública.

La referencia original permanece intacta. Para seguir desarrollando y elegir
modelos hace falta validación independiente en otros partidos. El informe
completo está en `output/pdf/informe_multimodal.pdf`.

## Preparación con uv

Desde la raíz del proyecto, en PowerShell:

```powershell
uv sync --extra multimodal --extra report
uv run python scripts/prepare_multimodal_models.py
uv run python -m mtah_2027.multimodal_features audit
uv run python -m mtah_2027.multimodal_features extract --duration 8
uv run python -m mtah_2027.multimodal_features extract --batch-size 4
uv run python -m mtah_2027.multimodal generate
uv run python -m mtah_2027.multimodal score --bootstrap 1000
uv run python scripts/check_metric_sensitivity.py
uv run python scripts/verify_multimodal_artifacts.py
uv run python scripts/build_multimodal_report.py
```

Si PyTorch no ve la GPU, instala la compilación CUDA compatible con el equipo
siguiendo https://pytorch.org/get-started/locally/. En la prueba documentada se
usó un entorno separado `.venv-multimodal`, Python 3.14 y PyTorch CUDA 12.8:

```powershell
uv pip install --python .venv-multimodal/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

En ese entorno, sustituye `uv run python` por `.venv-multimodal/Scripts/python.exe`.
El paquete local debe estar instalado (`uv pip install --python ... --no-deps -e .`).
El entorno original `.venv` no se reemplaza. El lockfile documenta el entorno uv;
los pesos se descargan con revisiones fijas y quedan registrados en el manifiesto.

## Entradas y flujo

- Tracking y Smart Tagging: `raw/tactical/`, mediante el cargador existente.
- Imagen y sonido: `raw/tactical/BAR-ATH_tactical.mp4`. No se mezcla broadcast,
  cuya línea temporal no coincide con la de evaluación.
- VideoMAE base congelado: 16 frames a 8 fps por clip, avance de 1 segundo.
  Se conserva todo el campo mediante letterboxing en lugar de recorte central.
- Una máscara HSV de césped produce una envolvente convexa dilatada. Pondera los
  tokens al extraer el embedding; no modifica los píxeles de entrada ni pretende
  ser una segmentación exacta de jugadores. Si falla, se usa la imagen sin padding.
- AST AudioSet congelado: audio mono de 16 kHz, embedding y puntuación `Whistle`.
  Se usa sigmoid por ser clasificación multietiqueta; no es una probabilidad
  calibrada de que haya pitado el árbitro.
- Regresión logística con estandarización y PCA (hasta 32 componentes) para D/activo.
  Aprende solo de pseudoetiquetas de alta pureza producidas por Smart Tagging y
  tracking. División cronológica 70/30 con margen de 5 segundos.
- H/A: evidencia geométrica y fases automáticas, invirtiendo los tags defensivos.
  Decodificación de tres estados con Viterbi, coste fijo de cambio de 5.

Los clips de audio duran 2 segundos y AST los rellena a la longitud esperada por
el checkpoint. Este desajuste con su preentrenamiento debe medirse; usar un
checkpoint no equivale a tener un detector de árbitros validado.

## Variantes predefinidas

1. `baseline_preserved`: reproducción exacta del algoritmo anterior.
2. `tracking_states`: geometría + fases automáticas + Viterbi.
3. `tracking_audio`: anterior + refuerzo suave de silbato donde ya hay indicios de D.
4. `fusion_global`: clasificador D usando tracking, embeddings visuales globales y audio.
5. `fusion_field`: igual, con pooling visual ponderado por máscara del campo.

Todas se generan antes de leer GT. `generate` no importa el evaluador, ni lee el
GT, ni elige un ganador. `score` invoca el código oficial una vez para comprobar
alineación y medir el conjunto público. No hay búsqueda de hiperparámetros.
La puntuación pública no autoriza escoger entre variantes: RULES.md y EVALUATION.md
reservan esos cinco minutos a comprobar el funcionamiento.

## Métricas

- Principal: `spell_f1_mean`, media F1 de posesiones con IoU temporal 0.3/0.4/0.5/0.6/0.7.
- Complementarias: F1 de D y su recall, macroF1, transF1 a +/-12 y +/-25 frames,
  latencia absoluta, fragmentación y duración/cantidad de posesiones.
- Incertidumbre: bootstrap oficial de 1.000 réplicas a nivel de segmentos/posesiones.
  El intervalo generado es de percentiles 5-95 (90%), no un intervalo del 95%.
- El F1 de pseudoetiquetas solo mide acuerdo con un profesor automático ruidoso;
  nunca se presenta como calidad real de posesión.

Para elegir modelos o parámetros hace falta validación en otros partidos con
etiquetas accesibles. No se crean etiquetas manuales del partido del reto.

## Archivos de salida y privacidad

`out/multimodal/` contiene pesos, embeddings, audio local, pseudoetiquetas, modelos,
CSV completos, tiempos, hashes y métricas. Todo permanece ignorado por Git. Los
vídeos, el sonido y las características se procesan localmente; solo se descargan
pesos públicos. El informe y su generador no incluyen fotogramas del partido.

Las inferencias son offline: los clips centrados, el suavizado y Viterbi pueden
utilizar contexto futuro. La extracción completa se distingue de la prueba de
8 segundos; se rechaza puntuar una caché parcial como si fuera el partido entero.

## Pruebas

```powershell
uv run python -m unittest discover -s tests -v
```

Se verifican límites de estados, conservación de D/X, eliminación de impulsos
aislados, máscara sin padding y lectura de pipes con fragmentos incompletos.
El evaluador oficial valida además cada CSV contra los 199.319 frames esperados.

## Referencias

- https://huggingface.co/docs/transformers/model_doc/videomae
- https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593
- https://huggingface.co/docs/transformers/model_doc/audio-spectrogram-transformer
- https://github.com/metrica-sports/more-than-a-hack-2027/blob/main/RULES.md
- https://github.com/metrica-sports/more-than-a-hack-2027/blob/main/EVALUATION.md
