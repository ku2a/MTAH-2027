"""Portable ball-free dead models trained on external Metrica and DFL matches.

Compared with the historical baseline, features never cross period boundaries and
HistGB early stopping is disabled: no random frame validation split is allowed.
Only subsampled training matrices persist. No public competition labels are read.
Thread limits (for example OMP_NUM_THREADS=2) are the caller's responsibility.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "explore"))
import deadlib  # noqa: E402
import dfl_lib  # noqa: E402
import metrica_lib  # noqa: E402

CACHE_DIR = ROOT / "out" / "alex" / "dead"
WINDOWS_S = (1, 2, 4, 8)
RECIPE_VERSION = "external-dead-periods-v1"


def _counts(values):
    values = np.asarray(values)
    if (values.ndim != 1 or not len(values) or not np.isfinite(values).all()
            or (values < 0).any() or (values != np.floor(values)).any()):
        raise ValueError("counts must be a nonempty vector of nonnegative integer counts")
    return values.astype(np.int64)


def _matches(sources, exclude):
    sources = tuple(sources)
    if not sources or len(set(sources)) != len(sources) or set(sources) - {"metrica", "dfl"}:
        raise ValueError("sources must contain unique metrica and/or dfl names")
    matches = []
    if "metrica" in sources:
        matches.extend((f"M{gid}", metrica_lib, gid, gid) for gid in (1, 2, 3))
    if "dfl" in sources:
        if not dfl_lib.MATCHES:
            raise FileNotFoundError("No DFL matches found; run scripts/download_dfl.py first")
        matches.extend((f"D{gid}", dfl_lib, gid, 100 + i)
                       for i, gid in enumerate(sorted(dfl_lib.MATCHES)))
    known = {f"M{gid}" for gid in (1, 2, 3)} | {f"D{gid}" for gid in dfl_lib.MATCHES}
    if set(exclude) - known:
        raise ValueError("Unknown exclusion ID; use M1/M2/M3 or D followed by a DFL match ID")
    result = [m for m in matches if m[0] not in exclude]
    if not result:
        raise ValueError("No training matches remain after exclusions")
    return result


def _raw_files(loader, gid):
    if loader is metrica_lib:
        directory = Path(loader.MDIR) / f"Sample_Game_{gid}"
        if gid in (1, 2):
            suffixes = ("RawTrackingData_Home_Team.csv", "RawTrackingData_Away_Team.csv", "RawEventsData.csv")
        else:
            suffixes = ("metadata.xml", "tracking.txt", "events.json")
        paths = [directory / f"Sample_Game_{gid}_{suffix}" for suffix in suffixes]
    else:
        paths = []
        for kind in ("02_01_matchinformation", "03_02_events_raw", "04_03_positions_raw_observed"):
            found = sorted(Path(loader.DDIR).glob(f"DFL_{kind}_*DFL-MAT-{gid}.xml"))
            if len(found) != 1:
                raise FileNotFoundError(f"Expected one DFL {kind} file for {gid}")
            paths.extend(found)
    for path in paths:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing or empty external input: {path}")
    return paths


def _cache_key(loader, gid, seed, counts, step):
    recipe = dict(version=RECIPE_VERSION, gid=str(gid), seed=seed, step=step, windows=WINDOWS_S,
                  packages={p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn")})
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode())
    digest.update(np.ascontiguousarray(counts, dtype="<i8").tobytes())
    paths = [Path(__file__), Path(deadlib.__file__), Path(loader.__file__), *_raw_files(loader, gid)]
    for path in paths:
        digest.update(path.name.encode())
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()[:24]


def _load_fresh(loader, gid):
    # Existing loaders use unversioned caches. A temporary parse cache prevents
    # stale loader output from entering our content-addressed training cache.
    previous = loader.CACHE
    try:
        with tempfile.TemporaryDirectory(prefix="mtah-external-dead-") as directory:
            loader.CACHE = directory
            return loader.load_game(gid)
    finally:
        loader.CACHE = previous


def _training_arrays(game, pitch, counts, seed, step, is_dfl):
    valid = np.isin(game.period, (1, 2))
    if is_dfl:
        valid &= game.status >= 0
        labels = game.status == 0
    else:
        labels = game.dead
    # Preserve the historical subsampling phase across both halves.
    selected = np.zeros(len(valid), bool)
    selected[np.flatnonzero(valid)[::step]] = True
    xs, ys, names = [], [], None
    for degraded in (False, True):
        rng = np.random.default_rng(seed)
        # Process contiguous period runs independently, including any recording gaps.
        edges = np.r_[0, np.flatnonzero(np.diff(game.period) != 0) + 1, len(valid)]
        for start, stop in zip(edges[:-1], edges[1:]):
            if game.period[start] not in (1, 2):
                continue
            mask = selected[start:stop]
            if not mask.any():
                continue
            xy = game.xy[start:stop]
            if degraded:
                xy = deadlib.truncate_like(xy, counts, rng=rng)
            features = deadlib.dead_features(xy, game.team, pitch, windows_s=WINDOWS_S)
            current_names = list(features.columns)
            if names is not None and current_names != names:
                raise ValueError("Dead feature schema changed between periods")
            names = current_names
            xs.append(features.to_numpy()[mask].astype(np.float32))
            ys.append(labels[start:stop][mask].astype(np.int8))
            del features, xy
    if not xs:
        raise ValueError("External match contains no labeled training rows")
    return np.concatenate(xs), np.concatenate(ys), np.asarray(names)


def prepare_match(match, counts, step=5):
    """Return cached subsampled (X, y, feature_names) for one external match."""
    if not isinstance(step, int) or step < 1:
        raise ValueError("step must be a positive integer")
    counts = _counts(counts)
    identifier, loader, gid, seed = match
    key = _cache_key(loader, gid, seed, counts, step)
    path = CACHE_DIR / f"{identifier}_{key}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as cached:
            return cached["X"], cached["y"], cached["names"]
    game = _load_fresh(loader, gid)
    pitch = metrica_lib.PITCH if loader is metrica_lib else game.info["pitch"]
    X, y, names = _training_arrays(game, pitch, counts, seed, step, loader is dfl_lib)
    del game
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=CACHE_DIR, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, X=X, y=y, names=names)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return X, y, names


def train_dead_model(counts, sources=("metrica",), exclude=(), step=5, max_iter=300):
    """Fit on external matches, returning (classifier, sampled training dead prior).

    Exclusion IDs are M1/M2/M3 or D<match_id>. Unlike the historical baseline,
    early_stopping=False prevents an internal random split of adjacent frames.
    """
    counts = _counts(counts)
    matrices, labels, names = [], [], None
    for match in _matches(sources, exclude):
        X, y, current_names = prepare_match(match, counts, step)
        if names is not None and not np.array_equal(names, current_names):
            raise ValueError("Feature schemas differ across external matches")
        names = current_names
        matrices.append(X)
        labels.append(y)
    X, y = np.concatenate(matrices), np.concatenate(labels)
    del matrices, labels
    if len(np.unique(y)) != 2:
        raise ValueError("Training requires both live and dead labels")
    model = HistGradientBoostingClassifier(max_iter=max_iter, random_state=0, early_stopping=False)
    model.fit(X, y)
    return model, float(y.mean())


def mixed_dead_model(counts, exclude=(), step=5, max_iter=300):
    """Fit the Metrica + DFL model without the excluded matches."""
    return train_dead_model(counts, ("metrica", "dfl"), exclude, step, max_iter)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Cache training matrices without fitting a model")
    prepare.add_argument("--source", choices=("metrica", "dfl"), required=True)
    prepare.add_argument("--counts", type=Path, help="Optional .npy count vector; otherwise use BAR-ATH counts")
    prepare.add_argument("--step", type=int, default=5)
    args = parser.parse_args()
    if args.counts is not None:
        counts = np.load(args.counts, allow_pickle=False)
    else:
        from dfl_emissions import barath_counts
        counts = barath_counts()
    for match in _matches((args.source,), ()):
        X, y, _ = prepare_match(match, counts, args.step)
        print(f"{match[0]}: cached {len(y)} rows, {X.shape[1]} features, dead prior {y.mean():.4f}", flush=True)
        del X, y


if __name__ == "__main__":
    main()
