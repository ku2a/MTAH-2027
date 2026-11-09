#!/bin/sh
# Regenera la entrega e1_v7 desde cero (Git Bash en Windows o sh en Linux/macOS). Ver README.md.
#
#   export MTAH_DATA_DIR=...        # datos del reto (tactical/) y de la DFL (external/idsse/)
#   sh dfl/regenerar_e1.sh          # desde la carpeta que contiene more-than-a-hack-2027/, pablo_v6/ y dfl/
#
# Supone hecho: clon oficial, pablo_v6 (git archive 524becb + uv sync + docs/more-than-a-hack-2027 + Metrica),
# .venv-idsse en dfl/ y los XML de la DFL. Ninguna caché previa: todo lo derivado se calcula aquí, en
# MTAH_DATA_DIR/cache/ y en pablo_v6/out/. Los pasos que leen BAR-ATH solo imprimen cifras agregadas.
set -e
: "${MTAH_DATA_DIR:?define MTAH_DATA_DIR}"
RAIZ=$(pwd)
PY="$RAIZ/pablo_v6/.venv/Scripts/python.exe"
[ -x "$PY" ] || PY="$RAIZ/pablo_v6/.venv/bin/python"
PYX="$RAIZ/dfl/.venv-idsse/Scripts/python.exe"
[ -x "$PYX" ] || PYX="$RAIZ/dfl/.venv-idsse/bin/python"
export OMP_NUM_THREADS=4
MATCHES="J03WMX J03WN1 J03WOH J03WOY J03WPY J03WQQ J03WR9"
paso() { echo; echo "=== $1 ($(date +%H:%M:%S))"; }

paso "1/7 datos externos con el sha256 esperado"
"$PY" -u dfl/verify_external.py "$RAIZ/pablo_v6"

paso "2/7 XML de la DFL -> npz"
"$PYX" -u dfl/idsse_cache.py

paso "3/7 jugadores visibles por frame de BAR-ATH (bloques oficiales)"
"$PY" -u dfl/barath_counts.py

cd "$RAIZ/pablo_v6"
paso "4/7 features de BAR-ATH (sin etiquetas ni entrenamiento)"
"$PY" -u ../dfl/barath_features.py

paso "5/7 modelo de huecos del balón de BAR-ATH (estado D del modelo externo)"
"$PY" -u ../dfl/barath_gap_model.py

paso "6/7 features de entrenamiento de la DFL degradada (7 partidos, 4 a la vez)"
export OMP_NUM_THREADS=2
printf "%s\n" $MATCHES | xargs -P 4 -I{} "$PY" -u ../dfl/make_e1.py build {}
export OMP_NUM_THREADS=4

paso "7/7 modelos y CSV de BAR-ATH"
"$PY" -u ../dfl/make_e1.py
cd "$RAIZ"
sha256sum more-than-a-hack-2027/evaluation/results/e1_v7.csv
"$PY" more-than-a-hack-2027/evaluation/validate_submission.py more-than-a-hack-2027/evaluation/results/e1_v7.csv
echo "esperado: 2751cc5fbe9876d4e7014425e516d9000fe57e0de7e8606fa48b50ebf9ce3a7b"
