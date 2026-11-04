# Variantes de la v6 con datos externos

Scripts para regenerar las variantes candidatas:
- `v6_deadMD.csv`: la v6 (`scripts/make_submission.py --variant v6`) con los datos de entrenamiento del modelo de
  balón parado cambiados (3 partidos de Metrica + 7 de DFL en lugar de solo Metrica). Mismas features, mismo modelo
  y mismo decodificador.
- **`e1_v2.csv` (candidata actual)**: E1 sin nada entrenado ni ajustado con BAR-ATH (correo de la organización del
  03/11). No ejecuta el build de la v6 y usa las partes oficiales (`games.half_video_blocks`). Sus parámetros
  (ventanas de balón parado 8 s, limpieza de porteros, temperatura 0,4, sin Metrica en el entrenamiento) se eligieron
  solo en la DFL y en Metrica, con criterios fijados antes de ver resultados.
- `ext_E1_c1.csv` (anterior): además, el modelo de equipo entrenado solo con los 7 partidos de DFL y su posesión convertida a
  la definición del reto, en lugar de pseudo-etiquetas del propio partido. La verdad pública no se usa.

**Todavía no forman parte del pipeline de entrega.** Los scripts que leen datos del partido solo imprimen cifras
agregadas.

## Datos externos

- DFL / IDSSE: Bassek, Rein, Weber y Memmert (2025), *Scientific Data*, doi:10.1038/s41597-025-04505-y,
  licencia CC-BY 4.0 (mirror `huggingface.co/datasets/pysport/idsse-data`). 7 partidos de otra liga.
- Metrica Sports sample data (3 partidos), con `scripts/download_metrica.py`.

## Estructura que suponen

```
C:\hack-lamasia\
  more-than-a-hack-2027\   clon del repo oficial (games.py, evaluador, .venv con numpy/pandas)
  pablo_v6\                rama kura-eda exportada con git archive + uv sync (pipeline de la v6)
  dfl\                     estos scripts + .venv propio (Python 3.11: kloppy, lxml, numpy, pandas)
MTAH_DATA_DIR\             datos del reto (nunca en el repo); external\idsse\ y cache\ para la DFL
```

## Orden

| paso | comando | entorno |
|---|---|---|
| 1 | `sh download_idsse.sh` (2,6 GB de XML de la DFL) | — |
| 2 | `python idsse_cache.py` (XML → `.npz`) | `.venv` de dfl |
| 3 | `python barath_counts.py` (jugadores visibles por frame de BAR-ATH, para la aumentación) | `.venv` del clon oficial |
| 4 | `python make_v6_deaddfl.py` → `v6_deadMD.csv` y `v6_rebuild.csv` (control: la v6 de siempre) | `.venv` de pablo_v6, desde `pablo_v6\`, `OMP_NUM_THREADS=4` |
| 5 | `python barath_gap_model.py` (huecos del balón de BAR-ATH para degradar la DFL; el estado de balón parado sale del modelo externo, sin verdad) | como el paso 4 |
| 6 | `python dfl_v6.py --seed 0` (P(equipo) y máscaras de la DFL degradada) | como el paso 4 |
| 7 | `python dfl_teacher.py` (features de la DFL) | como el paso 4 |
| 8 | `python make_v6_external.py` → `ext_E1_c1.csv` y las variantes `ext_E1_c2`, `ext_E2_c1`, `ext_E2_c2` | como el paso 4 |
| 9 | `python make_e1.py build <partido>` para cada partido de la DFL (features de entrenamiento con los huecos del paso 5) | como el paso 4 |
| 10 | `python make_e1.py` → `e1_v2.csv` | como el paso 4 |

Para `e1_v2.csv` bastan los pasos 1-3, 5, 9 y 10, más las features de BAR-ATH de `featlib` (`FEAT_DIR`), que el
pipeline de la v6 calcula sin entrenar nada. `make_e1.py` no llama al build de la v6.

`make_v6_deaddfl.py` usa `dfllib.py`, `dfl_v6.py` y `dfl_dead.py`, y llama a `make_submission.build("v6")` sin
modificarlo. El paso 5 hace falta antes de cualquier script que degrade la DFL. `barath_gap_model.json` y los CSV
son derivados de los datos del reto: no se suben.
