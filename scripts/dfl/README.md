# E1: posesión con modelos entrenados solo con datos externos

`make_e1.py` genera el CSV de BAR-ATH sin entrenar ni ajustar nada con el partido dado (correo de la organización del
03/11). Los modelos de equipo y de balón parado se entrenan con 7 partidos de la DFL y 3 de Metrica. Todos los
parámetros se eligieron solo con esos datos, con criterios fijados antes de ver los resultados. No se usan la verdad
pública, el pitido ni el vídeo, ni constantes ligadas a frames del partido: las partes son los bloques oficiales
(`games.half_video_blocks`). La verdad pública, además, queda bloqueada en tiempo de ejecución
(`dfllib.forbid_public_truth`): si algo intentara leerla, el script fallaría.

Versión de la entrega: **`e1_v7`**. Las configuraciones anteriores (`v2` … `v6`) se conservan en el código solo como
historial; `make_e1.py v6` regenera la anterior (sha256 `d6f89df7…`, comprobado el 09/11 con el código actual).

## Qué hace

1. **DFL degradada como BAR-ATH.** Se le quitan trozos del balón con las tasas de huecos medidas en BAR-ATH (vivo /
   parado, sin verdad), se pierden jugadores (~7 %, episodios de ~4 s) y se añade un ruido de 0,3 m al balón. Sobre
   ella se calculan las mismas features que en BAR-ATH: 166 sin balón (forma de los equipos) y 54 con balón.
2. **Etiqueta de entrenamiento.** La posesión de la DFL es de último toque. Se convierte a la definición del reto: un
   tramo rival de menos de 1 s es un toque sin control, y el cambio de equipo se pone a mitad del vuelo del pase.
3. **Modelos de equipo** (HistGradientBoosting, 3 semillas). P_ball usa las features con balón. P_free usa las de sin
   balón más su cambio en ±2 s (`ctxlib.py`). Con el balón visible se combinan en un producto de expertos; sin él se
   usa solo P_free. Cada fila de entrenamiento pesa 1 / max(duración de su posesión, 2 s), con los pesos normalizados a
   media 1 y el prior ponderado igual (`make_e1.spell_weights`): así cada posesión cuenta casi lo mismo, sea corta o
   larga, y las cortas, que son las que más se pierden, no quedan ahogadas por las largas.
4. **Balón parado.** Un GBM sin balón entrenado con Metrica + DFL (`dfl_dead.py`), con jugadores ocultos como los
   oculta la cámara.
5. **Decodificación.** HMM conjunto H/A/D por parte (`hmm3.viterbi3` de `scripts/explore/`), con una duración mínima
   de los parones. Temperatura 0,2347 para el equipo: la que da en la DFL el mismo total de posesiones que el modelo
   sin pesos con 0,4 (bisección, sin mirar ninguna verdad); para el balón parado, `temp_d` 0,2 y `bias` 0.

## Datos externos

- **DFL / IDSSE:** Bassek, Rein, Weber y Memmert (2025), *Scientific Data*, doi:10.1038/s41597-025-04505-y, licencia
  CC-BY 4.0 (mirror `huggingface.co/datasets/pysport/idsse-data`). 7 partidos de la Bundesliga, con la posesión y el
  balón vivo / parado por frame que da el proveedor.
- **Metrica Sports sample data:** 3 partidos con eventos etiquetados por Metrica, descargados con
  `scripts/download_metrica.py` de la rama `kura-eda`.
- `external_sha256.txt` guarda el sha256 de los 30 ficheros. `verify_external.py` lo comprueba antes de empezar.

## Preparación (una vez)

Hacen falta Git, Git Bash (en Windows) y [uv](https://docs.astral.sh/uv/). Estructura, en una carpeta cualquiera:

```
<raíz>\
  more-than-a-hack-2027\           git clone https://github.com/metrica-sports/more-than-a-hack-2027
  pablo_v6\                        git archive 524becb de este repo (rama kura-eda) + uv sync --frozen
    docs\more-than-a-hack-2027\    otro clon del repo oficial (lo usa scripts/explore/common.py)
    data\external\metrica\         uv run python scripts/download_metrica.py
  dfl\                             estos scripts
    .venv-idsse\                   uv venv --python 3.11 .venv-idsse
                                   uv pip install --python .venv-idsse -r requirements-idsse.txt
MTAH_DATA_DIR\                     datos del reto (tactical\) y de la DFL (external\idsse\: sh dfl/download_idsse.sh)
```

```
git -C <este repo> archive 524becb | tar -x -C <raíz>/pablo_v6
cd <raíz>/pablo_v6 && uv sync --frozen
```

El commit `524becb` ("Write submission CSV with LF line endings on every OS", 29/10) es el código de Pablo que se usa,
sin modificar: features (`fe_geometry`, `fb_ball`), limpieza de porteros (`gklib`), modelo de D (`deadlib`) y
decodificador (`hmm3`, `make_submission.decode`). Versiones que fija su `uv.lock`: Python 3.12.0, numpy 2.5.4,
scikit-learn 1.9.1, pandas 3.1.0, scipy 1.18.1.

## Regenerar `e1_v7.csv`

Con un solo comando, desde `<raíz>` en Git Bash:

```
export MTAH_DATA_DIR=<ruta a los datos>
sh dfl/regenerar_e1.sh
```

| paso | script | qué hace | lee BAR-ATH |
|---|---|---|---|
| 1 | `verify_external.py` | sha256 de los datos externos | no |
| 2 | `idsse_cache.py` | XML de la DFL → `.npz` | no |
| 3 | `barath_counts.py` | jugadores visibles por frame (para ocultar jugadores en el entrenamiento de D) | sí, sin verdad |
| 4 | `barath_features.py` | features de BAR-ATH; ni etiquetas ni entrenamiento | sí |
| 5 | `barath_gap_model.py` | 6 tasas de huecos del balón; el estado D sale del modelo externo | sí, sin verdad |
| 6 | `make_e1.py build <partido>` ×7 | features de entrenamiento de la DFL degradada | no |
| 7 | `make_e1.py` | entrena con la DFL y Metrica, predice BAR-ATH y escribe el CSV | sí |

El CSV sale en `more-than-a-hack-2027/evaluation/results/e1_v7.csv`, con saltos de línea `\n`. Lo derivado se guarda
en `MTAH_DATA_DIR/cache/` y en `pablo_v6/out/`; nada se escribe dentro de un repo. Los pasos que leen BAR-ATH solo
imprimen cifras agregadas.

**Resultado esperado:** sha256 `2751cc5fbe9876d4e7014425e516d9000fe57e0de7e8606fa48b50ebf9ce3a7b` (e1_v7). Se comprobó
el 09/11/2026 con 4 y con 8 hilos; con el mismo código, `make_e1.py v6` sigue dando el sha de e1_v6
(`d6f89df72217ec3ec4e72615c3a04f7d3b24321276bf099e1b94c8e0408c64b6`). e1_v6 se comprobó el 08/11/2026 en una copia
limpia: carpetas nuevas, sin ninguna caché previa, con entornos creados desde `uv.lock` y `requirements-idsse.txt`, y
todos los intermedios (features de BAR-ATH, npz de la DFL, recuentos y modelo de huecos) salieron idénticos a los
originales. Tiempo: 1 h 20 min en un portátil (paso 4, 15 min; paso 6, 36 min; paso 7, 13 min). Los pasos 1 a 6 no cambian de e1_v6 a
e1_v7. La copia limpia de e1_v7 está pendiente.

## Qué se usa de BAR-ATH y por qué (para el documento técnico)

- **Entradas del modelo:** tracking, visibilidad del balón, balón fuera del campo y las features calculadas a partir
  de ellos.
- **Estadísticas sin verdad, para degradar la DFL de entrenamiento:** las tasas de huecos del balón (paso 5) y los
  jugadores visibles por frame (paso 3). La duplicación de jugadores de la degradación tipo cámara del juez, que no
  forma parte de la entrega, también sale de BAR-ATH. Es la "zona gris" consultada a la organización: no se usa
  ninguna etiqueta, ni verdadera ni pseudo-etiqueta.
- **Nada de BAR-ATH se usa para entrenar, ajustar ni elegir.** Los modelos se entrenan con la DFL y Metrica, y las
  decisiones (ventanas de D, limpieza de porteros, temperatura, parámetros de D, contexto temporal, pesos por duración
  de la posesión) se tomaron con los jueces externos.

La validación (jueces DFL y Metrica, guarda RV2 y regla de ruido entre semillas) está en el repo privado de notas
del equipo.
