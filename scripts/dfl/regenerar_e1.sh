#!/bin/sh
# Regenera la entrega e1_v10 desde cero (Git Bash en Windows o sh en Linux/macOS). Ver README.md.
#
#   export MTAH_DATA_DIR=...        # datos del reto (tactical/) y de la DFL (external/idsse/)
#   sh dfl/regenerar_e1.sh          # desde la carpeta que contiene more-than-a-hack-2027/, pablo_v6/ y dfl/
#
# Supone hecho: clon oficial, pablo_v6 (git archive 524becb + uv sync + docs/more-than-a-hack-2027 + Metrica),
# .venv-idsse en dfl/ y los XML de la DFL. SkillCorner open data se descarga aquí (paso 5, ~1,7 GB), fijado a un commit
# y comprobado con skillcorner_sha256.txt. Ninguna caché previa: todo lo derivado se calcula aquí, en
# MTAH_DATA_DIR/cache/ y en pablo_v6/out/. Los pasos que leen BAR-ATH solo imprimen cifras agregadas.
# Hasta el 11/11 regeneraba e1_v7 (sha 2751cc5f...), con el modelo de huecos de BAR-ATH (barath_gap_model.py) en el
# paso 5; e1_v10 ya no lo usa.
set -e
: "${MTAH_DATA_DIR:?define MTAH_DATA_DIR}"
RAIZ=$(pwd)
PY="$RAIZ/pablo_v6/.venv/Scripts/python.exe"
[ -x "$PY" ] || PY="$RAIZ/pablo_v6/.venv/bin/python"
PYX="$RAIZ/dfl/.venv-idsse/Scripts/python.exe"
[ -x "$PYX" ] || PYX="$RAIZ/dfl/.venv-idsse/bin/python"
export OMP_NUM_THREADS=4
MATCHES="J03WMX J03WN1 J03WOH J03WOY J03WPY J03WQQ J03WR9"
SKILLCORNER_COMMIT=4340d274572876239c154c90bc507a9b3250a656
CSV=more-than-a-hack-2027/evaluation/results/e1_v10.csv
ESPERADO=0672ecaa46ce80ceeb82cb21b565c1006802c89c590d4db7471d066dd34f4cc7
paso() { echo; echo "=== $1 ($(date +%H:%M:%S))"; }

paso "1/8 datos externos (DFL y Metrica) con el sha256 esperado"
"$PY" -u dfl/verify_external.py "$RAIZ/pablo_v6"

paso "2/8 XML de la DFL -> npz"
"$PYX" -u dfl/idsse_cache.py

paso "3/8 jugadores visibles por frame de BAR-ATH (bloques oficiales)"
"$PY" -u dfl/barath_counts.py

paso "4/8 SkillCorner open data (commit fijo; cada fichero con el sha256 anotado)"
"$PY" -I -X utf8 -u dfl/skillcorner_download.py "$SKILLCORNER_COMMIT"

paso "5/8 modelo de huecos del balón medido en SkillCorner"
"$PY" -I -X utf8 -u dfl/skillcorner_gap_model.py

cd "$RAIZ/pablo_v6"
paso "6/8 features de BAR-ATH (sin etiquetas ni entrenamiento)"
"$PY" -u ../dfl/barath_features.py

paso "7/8 features de entrenamiento de la DFL degradada con los huecos de SkillCorner (7 partidos, 4 a la vez)"
export OMP_NUM_THREADS=2
printf "%s\n" $MATCHES | xargs -P 4 -I{} "$PY" -u ../dfl/make_e1.py build {}
export OMP_NUM_THREADS=4

paso "8/8 modelos y CSV de BAR-ATH (e1_v10)"
"$PY" -u ../dfl/make_e1.py
cd "$RAIZ"
"$PY" more-than-a-hack-2027/evaluation/validate_submission.py "$CSV"
SHA=$(sha256sum "$CSV" | cut -d' ' -f1)
echo "sha256:   $SHA"
echo "esperado: $ESPERADO"
[ "$SHA" = "$ESPERADO" ] && echo "OK: e1_v10 regenerado idéntico" || { echo "ERROR: el CSV no coincide"; exit 1; }
