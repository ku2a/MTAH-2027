# E1: posesión con modelos entrenados solo con datos externos

`make_e1.py` genera el CSV de BAR-ATH sin entrenar ni ajustar nada con el partido dado (correo de la organización del
03/11): los modelos de equipo y de balón parado se entrenan con 7 partidos de la DFL y 3 de Metrica, y todos los
parámetros se eligieron solo en esos datos, con criterios fijados antes de ver resultados. No se usan la verdad
pública, el pitido ni el vídeo, ni constantes ligadas a frames del partido: las partes son los bloques oficiales
(`games.half_video_blocks`).

Versión actual: **`e1_v6`** (`python make_e1.py`). Las configuraciones anteriores (`v2` … `v5`) se conservan en el
código solo como historial: dependían de recuentos calculados con una constante de frame y no se regeneran desde aquí.

## Qué hace

1. **DFL degradada como BAR-ATH**: huecos del balón con las tasas medidas en BAR-ATH (vivo / parado, sin verdad),
   jugadores perdidos (~7 %, episodios de ~4 s) y ruido de 0,3 m en el balón. Sobre ella, las mismas features que en
   BAR-ATH: 166 sin balón (forma de los equipos) y 54 con balón.
2. **Etiqueta de entrenamiento**: la posesión de la DFL (último toque) convertida a la definición del reto: un tramo
   rival de menos de 1 s es un toque sin control, y el cambio se pone a mitad del vuelo del pase.
3. **Modelos de equipo** (HistGradientBoosting, 3 semillas): P_ball con las features de balón y P_free con las de sin
   balón más su cambio en ±2 s (`ctxlib.py`); producto de expertos con el balón visible, P_free sin él.
4. **Balón parado**: GBM sin balón entrenado con Metrica + DFL (`dfl_dead.py`), con jugadores ocultos como la cámara.
5. **Decodificación**: HMM conjunto H/A/D por parte (`hmm3.viterbi3` de `scripts/explore/`), con duración mínima de
   los parones; T 0,4 para el equipo y `temp_d` 0,2, `bias` 0 para el balón parado.

## Datos externos

- DFL / IDSSE: Bassek, Rein, Weber y Memmert (2025), *Scientific Data*, doi:10.1038/s41597-025-04505-y,
  licencia CC-BY 4.0 (mirror `huggingface.co/datasets/pysport/idsse-data`). 7 partidos de la Bundesliga, posesión y
  balón vivo / parado por frame del proveedor.
- Metrica Sports sample data (3 partidos, eventos etiquetados por Metrica), con `scripts/download_metrica.py`.

## Estructura que suponen

```
C:\hack-lamasia\
  more-than-a-hack-2027\   clon del repo oficial (games.py, evaluador, .venv con numpy/pandas)
  pablo_v6\                rama kura-eda exportada con git archive + uv sync (featlib, deadlib, hmm3, features)
  dfl\                     estos scripts + .venv propio (Python 3.11: kloppy, lxml, numpy, pandas)
MTAH_DATA_DIR\             datos del reto (nunca en el repo); external\idsse\ y cache\ para la DFL
```

## Regenerar `e1_v6.csv`

| paso | comando | entorno |
|---|---|---|
| 1 | `sh download_idsse.sh` (2,6 GB de XML de la DFL) | — |
| 2 | `python idsse_cache.py` (XML → `.npz`) | `.venv` de dfl |
| 3 | `uv run python scripts/download_metrica.py` | `pablo_v6\` |
| 4 | features de BAR-ATH de `featlib.FEAT_DIR` (`scripts/explore/fe_geometry.py` y `fb_ball.py`; no entrenan nada) | `pablo_v6\` |
| 5 | `python barath_counts.py` (jugadores visibles por frame de BAR-ATH en los bloques oficiales) | `.venv` del clon oficial |
| 6 | `python barath_gap_model.py` (tasas de huecos del balón de BAR-ATH; el estado de balón parado sale del modelo externo) | `.venv` de pablo_v6, desde `pablo_v6\`, `OMP_NUM_THREADS=4` |
| 7 | `python make_e1.py build <partido>` para cada uno de los 7 partidos de la DFL (~16 min cada uno) | como el paso 6 |
| 8 | `python make_e1.py` → `evaluation/results/e1_v6.csv` del clon oficial (~15 min) | como el paso 6 |

Resultado esperado (comprobado con 4 y 8 hilos en la misma máquina): sha256
`5d998a7371dd4c8b1178a45aa4e3cb8b235973b64af14462304a59d091afde2d`. Falta probarlo en una copia limpia.

Los scripts que leen datos del partido solo imprimen cifras agregadas. `barath_gap_model.json`, las cachés y los CSV
son derivados de los datos del reto: no se suben. La validación (jueces DFL y Metrica, guarda RV2) está en el repo
privado de notas del equipo.
