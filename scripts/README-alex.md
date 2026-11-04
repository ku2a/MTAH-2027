# Reproduction and controlled variants on alex

Sources: Kura `7a3be5b8f0946bdf4a67e40b05602aeee15253ab` (through v7b),
Nieves `bc89671fbdc3abcbdd08abfa25ead5f871fc0369` (mixed dead training recipe).
`scripts/alex_provenance.json` lists the imported dependency closure. No branch merge was used.

The official competition clone must exist at `docs/more-than-a-hack-2027/`
(read only). On a fresh checkout obtain it with
`git clone https://github.com/metrica-sports/more-than-a-hack-2027 docs/more-than-a-hack-2027`.
The competition data bundle must be present locally.

Run from the repository root, with Python 3.12 and the dependencies pinned in `uv.lock`:

```sh
uv sync --locked
uv run python scripts/download_metrica.py
uv run python scripts/download_dfl.py
OMP_NUM_THREADS=2 uv run python scripts/alex_pipeline.py --variant v7b
```

The runner prepares audio/whistle and team features, generates
`out/submission/submission_v7b_strict.csv`, and runs the official schema validator.
It does not read public ground truth. `MTAH_DATA_DIR` can relocate the competition
bundle; external datasets live under `data/external/`. All data and caches stay ignored.
The strict wrapper disables the historical random frame holdout for early stopping.
It changes the fitted model, so the output is not a byte-identical historical v7b.
The reference variant selector still defaults to **v4**; v6, v7 and v7b remain selectable.

To regenerate directly after the feature preparation:

```sh
OMP_NUM_THREADS=2 uv run python scripts/alex_strict_submission.py --variant v7b
```

The final decoder inputs are saved under `out/alex/build_<variant>_<dead-training>_strict.npz`.
The mixed component is experimental and does not change any default:

```sh
OMP_NUM_THREADS=2 uv run python scripts/alex_strict_submission.py --variant v7b --dead-training external-metrica
OMP_NUM_THREADS=2 uv run python scripts/alex_strict_submission.py --variant v7b --dead-training mixed
```

`external-metrica` and `mixed` use the same extraction per half and disable random
frame validation for early stopping. Their comparison isolates the training corpus.
Comparison with historical `metrica` also changes those details. The production
D prior stays fixed at 0.352; this is an emission ablation, not an exact Nieves replica.
Generating a mixed candidate first builds the historical team/dead pipeline and then
replaces the dead probabilities, so the first run can be expensive.

Cheap component pilot (episode D F1, **not** possession spellF1):

```sh
OMP_NUM_THREADS=2 uv run python scripts/alex_dead_pilot.py
OMP_NUM_THREADS=2 uv run python scripts/alex_dead_pilot.py --final
```

Full external development pilot (costly; one match at a time, no public GT):

```sh
OMP_NUM_THREADS=2 uv run python scripts/alex_external_eval.py --matches M1 --masks 1 --dead-pilot
OMP_NUM_THREADS=2 uv run python scripts/alex_external_eval.py --matches M3 --masks 4
```

This pilot uses one seed and no early stopping; it does not reproduce the three-seed
v7b ensemble. Ball features are recomputed after masking. Match exclusion applies to
all supervised training; masks and conventions are repeated measures within a match.
The ten external matches have been studied before and are not a virgin test set.
No hidden BAR-ATH improvement can be inferred from these results.

Mechanical regression check:

```sh
uv run python scripts/check_dfl_cache.py
uv run python scripts/check_alex_protocol.py
```

Internal Spanish notes, experiment protocols, limitations and results are under
`docs/mtah-docs/`, intentionally ignored. The public scorer should be run only once
on a frozen candidate as a final check; no experiment above needs public labels.
