"""E1 según las normas del correo del 03/11: todo lo que se entrena o se ajusta sale de datos externos.

    cd C:\\hack-lamasia\\pablo_v6
    set OMP_NUM_THREADS=4
    .venv\\Scripts\\python.exe -u ..\\dfl\\make_e1.py build <partido>     # features de entrenamiento de la DFL
    .venv\\Scripts\\python.exe -u ..\\dfl\\make_e1.py                     # CSV de BAR-ATH

Diferencias con make_v6_external.py (ext_E1_c1):
  - No ejecuta el build de la v6, que entrena con pseudo-etiquetas de BAR-ATH. Solo toma de BAR-ATH sus entradas:
    tracking, visibilidad del balón, balón fuera y las features ya calculadas.
  - Partes = bloques puntuados oficiales (games.half_video_blocks) en vez de la detección con el pitido del vídeo.
  - La DFL de entrenamiento se degrada con barath_gap_model.json nuevo (estado D del modelo externo, no del HMM 0,2).
  - Lo demás (ventanas de D, limpieza de porteros, temperatura) sale de CONFIG, decidido en datos externos por
    dfl_e1_judge.py.
Escribe evaluation/results/<nombre>.csv del clon oficial con '\\n'. La verdad pública no se carga. Solo agregados.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import make_v6_external as ext  # noqa: E402  (añade las rutas de la v6)

import numpy as np  # noqa: E402

import dfllib  # noqa: E402
import featlib  # noqa: E402
import gklib  # noqa: E402
import make_submission as ms  # noqa: E402
import make_v6_deaddfl as base  # noqa: E402
import exp026_metrica_features as mf  # noqa: E402
import dfl_dead  # noqa: E402
from deadlib import dead_features, dedupe, mask_no_velocity  # noqa: E402
from dfl_teacher import SEEDS, STEP, fit_external, product  # noqa: E402
from dfl_v6 import PITCH, degraded_game, to_top_left  # noqa: E402
from metrica_lib import PITCH as M_PITCH, load_game  # noqa: E402
from mtah_2027 import atd  # noqa: E402

FEAT_DIR = os.path.join(dfllib.CACHE, "feat_v2")
# Elegido por dfl_e1_judge.py (03/11) solo con datos externos: ventanas 8 s, porteros limpios, T 0,4.
CONFIG = dict(name="e1_v2", t_ctrl=1.0, windows=ms.V6_WINDOWS_S, gk_clean=True, temp=0.4, metrica=False)


def feat_path(mid):
    return os.path.join(FEAT_DIR, mid + ".npz")


def build(mid):
    """Features de un partido de la DFL degradado (nivel 2, semilla 0, modelo de huecos nuevo) y su máscara de balón."""
    if os.path.exists(feat_path(mid)):
        return
    g, _ = degraded_game(mid, 0)
    periods = mf.periods_of(g)
    tr = mf.as_tracking(g)
    mf.point_globals_at(tr, periods)
    Xf, nf = mf.free_families(tr)
    Xb, nb = mf.ball_families()
    os.makedirs(FEAT_DIR, exist_ok=True)
    np.savez(feat_path(mid), Xf=Xf.astype(np.float32), Xb=Xb.astype(np.float32), nf=np.array(nf), nb=np.array(nb),
             vis=np.isfinite(g.ball[:, 0]))
    print(f"{mid}: features {Xf.shape[1]}+{Xb.shape[1]}, balón visible {np.isfinite(g.ball[:, 0]).mean():.1%}", flush=True)


def load_train(mid):
    z = np.load(feat_path(mid))
    return z["Xf"], z["Xb"], [str(x) for x in z["nf"]], [str(x) for x in z["nb"]], z["vis"]


def dead_train_sets(windows):
    """Conjuntos de entrenamiento de D (Metrica 3 + DFL 7) con las ventanas dadas, como dfl_dead.train_set."""
    old = dfl_dead.W
    dfl_dead.W = windows
    try:
        counts = np.load(dfl_dead.COUNTS)
        met = {gid: dfl_dead.train_set(g.xy, g.team, M_PITCH, g.dead, g.period > 0, counts, gid)
               for gid, g in ((gid, load_game(gid)) for gid in (1, 2, 3))}
        dfl = {}
        for i, mid in enumerate(dfllib.match_ids()):
            d = dfllib.load(mid)
            xy = to_top_left(dfllib.stacked(d, "players")).astype(np.float32)
            dead = dfllib.stacked(d, "status", 1) == 0
            play = np.ones(len(dead), bool)
            play[len(d["status_1"])] = False
            dfl[mid] = dfl_dead.train_set(xy, d["team"], PITCH, dead, play, counts, 100 + i)
    finally:
        dfl_dead.W = old
    return met, dfl


def team_training(mids, t_ctrl, extra=()):
    """Frames de entrenamiento de E1: 1 de cada 5 frames vivos con balón visible de cada partido de la DFL."""
    Xfs, Xbs, ys = [], [], []
    for mid in mids:
        d = dfllib.load(mid)
        ball, pl = dfllib.stacked(d, "ball")[:, :2], dfllib.stacked(d, "players").astype(np.float64)
        gt = dfllib.official_style(dfllib.gt_labels(d), ball, pl, d["team"], t_ctrl, True)
        Xf, Xb, _, _, vis = load_train(mid)
        idx = np.flatnonzero(((gt == "H") | (gt == "A")) & vis)[::STEP]
        Xfs.append(Xf[idx])
        Xbs.append(Xb[idx])
        ys.append((gt[idx] == "A").astype(np.int8))
    for Xf, Xb, y in extra:
        Xfs.append(Xf)
        Xbs.append(Xb)
        ys.append(y)
    return Xfs, Xbs, ys


def fit_team(Xfs, Xbs, ys):
    return dict(pb=[fit_external(Xbs, ys, s) for s in SEEDS], pf=[fit_external(Xfs, ys, s) for s in SEEDS],
                prior=float(np.concatenate(ys).mean()))


def team_probs(md, Xf, Xb):
    pb = np.mean([c.predict_proba(Xb)[:, 1] for c in md["pb"]], 0)
    pf = np.mean([c.predict_proba(Xf)[:, 1] for c in md["pf"]], 0)
    return product(pb, pf, md["prior"]), pf, md["prior"]


def main(cfg=CONFIG):
    halves = [tuple(h) for h in featlib.HALVES]  # bloques puntuados oficiales
    featlib.PLAY = halves
    tr = featlib.load_tracking()
    bv = tr.balon_visible
    bm = tr.metros(tr.balon)
    L, W = float(atd.CAMPO[0]), float(atd.CAMPO[1])
    with np.errstate(invalid="ignore"):
        ball_out = (bm[:, 0] < -ms.OUT_MARGIN) | (bm[:, 0] > L + ms.OUT_MARGIN) | \
                   (bm[:, 1] < -ms.OUT_MARGIN) | (bm[:, 1] > W + ms.OUT_MARGIN)

    team = tr.equipo.astype(np.int8)
    xy_d = dedupe(mask_no_velocity(tr.metros(tr.xy), tr.velocidad), team)
    Xd = dead_features(xy_d, team, atd.CAMPO, windows_s=cfg["windows"]).values
    del xy_d
    met, dfl = dead_train_sets(cfg["windows"])
    clf, prior_d = dfl_dead.fit(list(met.values()) + list(dfl.values()))
    p_dead = clf.predict_proba(Xd)[:, 1]
    del Xd

    X_free, X_ball = ext.barath_features(tr, halves) if cfg["gk_clean"] else raw_features()
    mids = dfllib.match_ids()
    extra = metrica_training(cfg["t_ctrl"]) if cfg["metrica"] else ()
    md = fit_team(*team_training(mids, cfg["t_ctrl"], extra))
    pv, pf, prior = team_probs(md, X_free, X_ball)
    del X_free, X_ball

    m = dict(p_vis=pv, p_free=pf, prior=prior, p_dead=p_dead, ball_out=ball_out, temp=cfg["temp"], periods=halves)
    old = ms.PRIOR_D
    ms.PRIOR_D = prior_d
    try:
        pred = ms.decode(m, bv)
    finally:
        ms.PRIOR_D = old
    base.write(cfg["name"], pred)
    play = featlib.play_mask(len(pred))
    print(f"{cfg}: D en lo puntuado {np.mean(pred[play] == 2):.1%}")
    return pred


def raw_features():
    """Features de BAR-ATH sin la limpieza de porteros, alineadas con las de la DFL."""
    X_free, nf_bar = featlib.load_families(ext.FREE5)
    nf_bar = [n.split(":", 1)[1] for n in nf_bar]
    X_ball, nb_bar = featlib.load_families(ms.BALL)
    _, _, nf, nb, _ = load_train(dfllib.match_ids()[0])
    return ext.aligned(X_free, nf_bar, nf), ext.aligned(X_ball, nb_bar, nb)


def metrica_training(t_ctrl, gids=(1, 2, 3)):
    """Frames de entrenamiento de los partidos de Metrica (verdad de eventos `mid`), alineados con la DFL."""
    import rv03_metrica_official_gt as rv03
    _, _, nf, nb, _ = load_train(dfllib.match_ids()[0])
    out = []
    for gid in gids:
        g = load_game(gid)
        z = np.load(os.path.join(featlib.OUT, f"exp026_game{gid}.npz"))
        gts, _ = rv03.official_style_gts(g)
        gt = gts["mid"]
        play = np.zeros(len(gt), bool)
        for a, b in z["periods"]:
            play[a:b] = True
        idx = np.flatnonzero(play & ((gt == 0) | (gt == 1)) & np.isfinite(g.ball[:, 0]))[::STEP]
        Xf = ext.aligned(z["X_free"], [str(n) for n in z["names_free"]], nf)
        Xb = ext.aligned(z["X_ball"], [str(n) for n in z["names_ball"]], nb)
        out.append((Xf[idx], Xb[idx], (gt[idx] == 1).astype(np.int8)))
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build(sys.argv[2])
    else:
        main()
