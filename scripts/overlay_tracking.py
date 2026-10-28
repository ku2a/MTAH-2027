# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy",
#     "opencv-python-headless",
#     "imageio-ffmpeg",
# ]
# ///
"""Pinta el tracking ATD sobre el video tactico usando la homografia.

Un circulo por jugador detectado, de color segun el equipo, mas el balon.
Sirve para dos cosas: comprobar a ojo que la alineacion de frames y la
homografia son correctas, y ver con que calidad de dato se trabaja de verdad
(huecos, slots que aparecen y desaparecen, balon perdido).

    uv run scripts/overlay_tracking.py --start 12650 --frames 400
    uv run scripts/overlay_tracking.py --public      # the 5 labelled minutes (11185-18684)
    uv run scripts/overlay_tracking.py --start 136000 --frames 15000 \
        --pred out/submission/submission_v3.csv       # 10 min of our predictions, no GT there
    uv run scripts/overlay_tracking.py --start 11185 --frames 79467 \
        --pred out/submission/submission_v4.csv --pred2 out/submission/submission_v5b.csv
                                                      # whole 1st half, v4 + v5b strip

Where the public ground truth covers the frame, the GT label is drawn as a big banner on
top, the frame border flashes for 1 s after every label change ("CHANGE A -> H"), and a
strip at the bottom shows the GT +/- 15 s around the current frame, so a change can be
seen coming. The player nearest to the ball gets a white ring and its team and distance
are printed in the HUD: comparing that with the banner is how to read, by eye, when the
ground truth decides possession has changed hands.

With --pred <csv> (a submission file, frame,label) the banner, flash and strip show our
predicted labels instead of the GT, prefixed with "PRED", so the model can be watched on
frames that have no public labels.

Las dependencias van en los metadatos PEP 723 de arriba, asi que `uv run` monta el
entorno solo y no hace falta tocar el del proyecto. imageio-ffmpeg trae su propio
binario de ffmpeg, que en este sistema no esta instalado.
"""

import argparse
import csv
import os
import sys
import xml.etree.ElementTree as ET
from itertools import islice

import cv2
import numpy as np

def _find_root(start):
    """Raiz del repo: el primer directorio hacia arriba que tenga pyproject.toml.

    Por marcador y no contando dirname(), porque este script ya se ha movido de
    carpeta dos veces y cada vez la cuenta de niveles quedaba mal, apuntando a un
    raw/ inexistente en lugar de fallar.
    """
    directory = os.path.dirname(os.path.abspath(start))
    while True:
        if os.path.isfile(os.path.join(directory, "pyproject.toml")):
            return directory
        parent = os.path.dirname(directory)
        if parent == directory:
            raise SystemExit("no encuentro la raiz del repo (pyproject.toml) desde "
                             + os.path.abspath(start))
        directory = parent


ROOT = _find_root(__file__)
DATA = os.path.join(ROOT, "data")
TACTICAL = os.path.join(DATA, "tactical", "tactical")
VIDEO = os.path.join(DATA, "BAR-ATH_tactical-001.mp4")
ATD_RAW = os.path.join(TACTICAL, "BAR-ATH_tactical_atd.txt")
ATD_META = os.path.join(TACTICAL, "BAR-ATH_tactical_atd.xml")
HOMOGRAPHY = os.path.join(TACTICAL, "BAR-ATH_tactical_homography.csv")
GT_PUBLIC = os.path.join(ROOT, "docs", "more-than-a-hack-2027",
                         "evaluation", "gt", "BAR-ATH_possession_gt_public.csv")

PITCH_L, PITCH_W = 105.3, 68.0
FPS = 25

# BGR. El local es azul y el visitante rojo a proposito: si los circulos caen
# sobre camisetas del color que les toca, la asignacion de equipo es correcta.
COLOR = {0: (235, 110, 40), 1: (50, 50, 235)}
COLOR_BALL = (60, 240, 255)
TEAM_LABEL = {0: "H", 1: "A"}

# Etiquetas del ground truth publico, para la chapa de informacion.
GT_COLOR = {"H": (235, 110, 40), "A": (50, 50, 235), "D": (170, 170, 170),
            "X": (110, 110, 110)}
GT_TEXT = {"H": "BARCELONA BALL (H)", "A": "ATHLETIC BALL (A)", "D": "DEAD BALL (D)",
           "X": "NO LABEL (X)"}
PUBLIC_WINDOW = (11185, 18684)  # inclusive, video frames with public GT labels
STRIP_SECONDS = 15              # the GT timeline strip shows +/- this many seconds
FLASH_FRAMES = FPS              # border flash duration after a GT label change


def team_of_each_track(meta_path=ATD_META):
    """Array sobre slots: 0 = equipo local, 1 = visitante.

    El primer Team del XML es el local -- la convencion FIFA/EPTS, la misma que
    usa el baseline oficial. Para este partido son 24 slots del Barcelona y 22
    del Athletic.
    """
    root = ET.parse(meta_path).getroot()
    home_id = next(team.get("id") for team in root.iter("Team"))
    return np.array([0 if p.get("teamId") == home_id else 1
                     for p in root.iter("Player")], dtype=np.int8)


def read_atd(start, n, path=ATD_RAW):
    """[(xs, ys, slots, ball)] para los frames de video [start, start+n).

    La linea i del fichero es frame_id i+1, que es el frame de video i, asi que
    basta con saltarse las primeras `start` lineas. Las coordenadas se
    devuelven en metros: el campo no es cuadrado, y mezclar ejes normalizados
    deforma cualquier distancia un 55%.
    """
    out = []
    with open(path) as handle:
        for offset, line in enumerate(islice(handle, start, start + n)):
            parts = line.rstrip("\n").split(":")
            frame_id = int(parts[0])
            if frame_id - 1 != start + offset:
                raise ValueError("ATD desalineado: linea {} dice frame_id {}"
                                 .format(start + offset, frame_id))

            xs, ys, slots = [], [], []
            for slot, group in enumerate(parts[1].split(";")):
                if group[0] == "N":
                    continue
                fields = group.split(",")
                xs.append(float(fields[0]))
                ys.append(float(fields[1]))
                slots.append(slot)

            fields = parts[2].split(",")
            ball = None if fields[0][0] == "N" else (float(fields[0]), float(fields[1]))
            out.append((np.array(xs), np.array(ys), np.array(slots, dtype=int), ball))
    return out


def read_homography(start, n, path=HOMOGRAPHY):
    """[(H, valid)] para [start, start+n). H es 3x3, o None donde valid es 0."""
    out = []
    with open(path) as handle:
        reader = csv.reader(handle)
        next(reader)
        for offset, row in enumerate(islice(reader, start, start + n)):
            if int(row[0]) != start + offset:
                raise ValueError("homografia desalineada en {}".format(start + offset))
            valid = row[11] == "1"
            matrix = (np.array([float(v) for v in row[1:10]]).reshape(3, 3)
                      if valid else None)
            out.append((matrix, valid))
    return out


def read_gt(path=GT_PUBLIC):
    """Etiquetas del ground truth publico por frame de video, o {} si no esta."""
    if not os.path.isfile(path):
        return {}
    with open(path) as handle:
        reader = csv.reader(handle)
        next(reader)
        return {int(frame): label for frame, label in reader}


def project(matrix, xs, ys):
    """Coordenadas normalizadas de campo -> pixeles. NaN donde cae detras de la camara."""
    points = np.stack([xs, ys, np.ones_like(xs)])
    projected = matrix @ points
    w = projected[2]
    w = np.where(np.abs(w) < 1e-9, np.nan, w)
    return projected[0] / w, projected[1] / w


def scale_at(matrix, x, y, metres=1.0):
    """Cuantos pixeles mide `metres` a lo ancho del campo en ese punto.

    La camara esta en perspectiva, asi que un jugador al fondo ocupa mucho
    menos que uno cerca. Sin esto los circulos salen todos del mismo tamano y
    el overlay parece mal alineado aunque no lo este.
    """
    dy = metres / PITCH_W
    (x0, x1), (y0, y1) = project(matrix, np.array([x, x]), np.array([y, y + dy]))
    distance = np.hypot(x1 - x0, y1 - y0)
    return float(distance) if np.isfinite(distance) else 10.0


def draw_frame(image, tracking, matrix, team_of_track, frame, show_slots):
    xs, ys, slots, ball = tracking
    height, width = image.shape[:2]

    if matrix is not None and len(xs):
        px, py = project(matrix, xs, ys)
        for i in range(len(xs)):
            if not (np.isfinite(px[i]) and np.isfinite(py[i])):
                continue
            if not (-200 < px[i] < width + 200 and -200 < py[i] < height + 200):
                continue
            centre = (int(round(px[i])), int(round(py[i])))
            radius = int(round(max(5.0, min(40.0, scale_at(matrix, xs[i], ys[i], 0.9)))))
            team = int(team_of_track[slots[i]])
            cv2.circle(image, centre, radius, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.circle(image, centre, radius, COLOR[team], 2, cv2.LINE_AA)
            if show_slots:
                cv2.putText(image, str(slots[i] + 1), (centre[0] + radius + 2, centre[1] - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(image, str(slots[i] + 1), (centre[0] + radius + 2, centre[1] - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR[team], 1, cv2.LINE_AA)

    nearest = None
    if ball is not None and len(xs):
        distance = np.hypot((xs - ball[0]) * PITCH_L, (ys - ball[1]) * PITCH_W)
        i = int(np.argmin(distance))
        nearest = (TEAM_LABEL[int(team_of_track[slots[i]])], float(distance[i]))
        if matrix is not None:
            nx, ny = project(matrix, xs[i:i + 1], ys[i:i + 1])
            if np.isfinite(nx[0]) and np.isfinite(ny[0]):
                radius = int(round(max(5.0, min(40.0, scale_at(matrix, xs[i], ys[i], 0.9)))))
                cv2.circle(image, (int(round(nx[0])), int(round(ny[0]))), radius + 6,
                           (255, 255, 255), 2, cv2.LINE_AA)

    ball_seen = ball is not None and matrix is not None
    if ball_seen:
        bx, by = project(matrix, np.array([ball[0]]), np.array([ball[1]]))
        if np.isfinite(bx[0]) and np.isfinite(by[0]):
            centre = (int(round(bx[0])), int(round(by[0])))
            cv2.circle(image, centre, 9, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(image, centre, 7, COLOR_BALL, -1, cv2.LINE_AA)
            cv2.line(image, (centre[0] - 18, centre[1]), (centre[0] - 11, centre[1]),
                     COLOR_BALL, 2, cv2.LINE_AA)
            cv2.line(image, (centre[0] + 11, centre[1]), (centre[0] + 18, centre[1]),
                     COLOR_BALL, 2, cv2.LINE_AA)
        else:
            ball_seen = False

    _draw_hud(image, frame, len(xs), ball_seen, nearest, team_of_track, slots)
    return image


def draw_gt(image, frame, gt_labels, gt_first, strip_colors, prefix=""):
    """Banner with the GT label, change flash and a +/- STRIP_SECONDS timeline strip.

    gt_labels is the list of labels for consecutive frames starting at gt_first, and
    strip_colors the matching (n, 3) uint8 BGR array, so the strip is one array slice.
    """
    index = frame - gt_first
    if not 0 <= index < len(gt_labels):
        return image
    height, width = image.shape[:2]
    label = gt_labels[index]
    color = GT_COLOR.get(label, (200, 200, 200))

    # Banner, top centre.
    text = prefix + GT_TEXT.get(label, label)
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    x0 = (width - text_w) // 2 - 24
    cv2.rectangle(image, (x0, 8), (x0 + text_w + 48, 8 + text_h + 26), color, -1)
    cv2.rectangle(image, (x0, 8), (x0 + text_w + 48, 8 + text_h + 26), (0, 0, 0), 2)
    cv2.putText(image, text, (x0 + 24, 8 + text_h + 13), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (255, 255, 255), 2, cv2.LINE_AA)

    # Flash for FLASH_FRAMES after the label changed.
    for back in range(1, FLASH_FRAMES + 1):
        if index - back < 0:
            break
        previous = gt_labels[index - back]
        if previous != label:
            cv2.rectangle(image, (0, 0), (width - 1, height - 1), color, 14)
            change = "CHANGE {} -> {}".format(previous, label)
            (change_w, _), _ = cv2.getTextSize(change, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            position = ((width - change_w) // 2, 8 + text_h + 70)
            cv2.putText(image, change, position, cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(image, change, position, cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (255, 255, 255), 2, cv2.LINE_AA)
            break

    # Timeline strip, bottom: GT from frame - span to frame + span, cursor in the middle.
    span = STRIP_SECONDS * FPS
    left, right, top, bar_h = 40, width - 40, height - 46, 22
    columns = np.linspace(index - span, index + span, right - left).round().astype(int)
    inside = (columns >= 0) & (columns < len(gt_labels))
    strip = np.full((right - left, 3), 40, dtype=np.uint8)
    strip[inside] = strip_colors[columns[inside]]
    image[top:top + bar_h, left:right] = strip[None, :, :]
    cv2.rectangle(image, (left, top), (right, top + bar_h), (0, 0, 0), 1)
    for second in range(-STRIP_SECONDS, STRIP_SECONDS + 1, 5):
        tick = left + int((second + STRIP_SECONDS) / (2.0 * STRIP_SECONDS) * (right - left))
        cv2.line(image, (tick, top + bar_h), (tick, top + bar_h + 6), (255, 255, 255), 1)
        cv2.putText(image, "{:+d}s".format(second) if second else "now", (tick - 14, top - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    middle = (left + right) // 2
    cv2.line(image, (middle, top - 4), (middle, top + bar_h + 4), (255, 255, 255), 3)
    return image


def draw_second(image, frame, labels2, first, colors2, main_labels, name):
    """Second prediction (--pred2): a strip above the main one and a small tag, red if it
    disagrees with the main label on the current frame."""
    index = frame - first
    if not 0 <= index < len(labels2):
        return image
    height, width = image.shape[:2]
    label, main = labels2[index], main_labels[index]
    span = STRIP_SECONDS * FPS
    left, right, top, bar_h = 40, width - 40, height - 46 - 40, 14
    columns = np.linspace(index - span, index + span, right - left).round().astype(int)
    inside = (columns >= 0) & (columns < len(labels2))
    strip = np.full((right - left, 3), 40, dtype=np.uint8)
    strip[inside] = colors2[columns[inside]]
    image[top:top + bar_h, left:right] = strip[None, :, :]
    cv2.rectangle(image, (left, top), (right, top + bar_h), (0, 0, 0), 1)
    differs = label != main
    tag = "{}: {}{}".format(name, label, "  (DIFF)" if differs else "")
    color = (60, 60, 255) if differs else (255, 255, 255)
    cv2.putText(image, tag, (width - 330, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(image, tag, (width - 330, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return image


def _draw_hud(image, frame, n_tracked, ball_seen, nearest, team_of_track, slots):
    panel = image[0:116, 0:560]
    cv2.rectangle(panel, (0, 0), (560, 116), (0, 0, 0), -1)
    cv2.addWeighted(panel, 0.45, image[0:116, 0:560], 0.55, 0, image[0:116, 0:560])

    seconds = frame / float(FPS)
    text = "frame {:>6}   {:02d}:{:02d}.{:02d}".format(
        frame, int(seconds // 60), int(seconds % 60), int(round(seconds % 1 * 100)))
    cv2.putText(image, text, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (255, 255, 255), 1, cv2.LINE_AA)

    n_home = int(np.sum(team_of_track[slots] == 0)) if len(slots) else 0
    n_away = n_tracked - n_home
    cv2.circle(image, (22, 58), 7, COLOR[0], -1, cv2.LINE_AA)
    cv2.putText(image, "Barcelona (H)  {}".format(n_home), (38, 64),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR[0], 1, cv2.LINE_AA)
    cv2.circle(image, (262, 58), 7, COLOR[1], -1, cv2.LINE_AA)
    cv2.putText(image, "Athletic (A)  {}".format(n_away), (278, 64),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR[1], 1, cv2.LINE_AA)

    cv2.circle(image, (22, 90), 7, COLOR_BALL, -1, cv2.LINE_AA)
    cv2.putText(image, "balon: {}".format("visible" if ball_seen else "PERDIDO"),
                (38, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                COLOR_BALL if ball_seen else (90, 90, 240), 1, cv2.LINE_AA)

    if nearest is not None:
        team, distance = nearest
        cv2.putText(image, "nearest: {} {:.1f} m".format(team, distance), (262, 96),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, GT_COLOR[team], 2, cv2.LINE_AA)


def open_writer(path, size, fps=FPS):
    """Escritor H.264 via imageio-ffmpeg, con cv2.VideoWriter como alternativa."""
    try:
        import imageio_ffmpeg
    except ImportError:
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        return writer.write, writer.release

    stream = imageio_ffmpeg.write_frames(
        path, size, fps=fps, codec="libx264", pix_fmt_in="bgr24",
        macro_block_size=1, output_params=["-crf", "20"])
    stream.send(None)
    return (lambda image: stream.send(image.tobytes())), stream.close


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=int, default=12650, help="primer frame de video")
    parser.add_argument("--frames", type=int, default=400, help="cuantos frames")
    parser.add_argument("--out", default=None, help="mp4 de salida")
    parser.add_argument("--slots", action="store_true",
                        help="numerar los slots de tracking")
    parser.add_argument("--pred", default=None,
                        help="submission csv (frame,label) to draw instead of the public GT")
    parser.add_argument("--pred2", default=None,
                        help="second submission csv, drawn as a thin strip + tag (e.g. v5b vs v4)")
    parser.add_argument("--public", action="store_true",
                        help="render the whole public GT window (overrides --start/--frames)")
    args = parser.parse_args()
    if args.public:
        args.start = PUBLIC_WINDOW[0]
        args.frames = PUBLIC_WINDOW[1] - PUBLIC_WINDOW[0] + 1

    out = args.out or os.path.join(
        ROOT, "out", "overlay_{}{}_{}.mp4".format(
            "pred_" if args.pred else "", args.start, args.start + args.frames - 1))
    os.makedirs(os.path.dirname(out), exist_ok=True)

    team_of_track = team_of_each_track()
    tracking = read_atd(args.start, args.frames)
    homographies = read_homography(args.start, args.frames)
    gt = read_gt(args.pred) if args.pred else read_gt()
    prefix = "PRED: " if args.pred else ""
    gt_first = args.start - STRIP_SECONDS * FPS
    gt_labels = [gt.get(f, "X") for f in range(gt_first, args.start + args.frames
                                                 + STRIP_SECONDS * FPS)]
    strip_colors = np.array([GT_COLOR.get(label, (200, 200, 200)) for label in gt_labels],
                            dtype=np.uint8)
    labels2 = colors2 = None
    if args.pred2:
        second = read_gt(args.pred2)
        labels2 = [second.get(f, "X") for f in range(gt_first, args.start + args.frames
                                                     + STRIP_SECONDS * FPS)]
        colors2 = np.array([GT_COLOR.get(label, (200, 200, 200)) for label in labels2], dtype=np.uint8)
        name2 = os.path.splitext(os.path.basename(args.pred2))[0].replace("submission_", "")
    if len(tracking) != args.frames or len(homographies) != args.frames:
        raise SystemExit("el rango pedido se sale de los datos")

    capture = cv2.VideoCapture(VIDEO)
    if not capture.isOpened():
        raise SystemExit("no se puede abrir {}".format(VIDEO))
    capture.set(cv2.CAP_PROP_POS_FRAMES, args.start)

    write = release = None
    n_invalid = n_no_ball = 0
    for offset in range(args.frames):
        ok, image = capture.read()
        if not ok:
            raise SystemExit("fallo leyendo el frame {}".format(args.start + offset))
        if write is None:
            write, release = open_writer(out, (image.shape[1], image.shape[0]))

        frame = args.start + offset
        matrix, valid = homographies[offset]
        n_invalid += not valid
        n_no_ball += tracking[offset][3] is None
        draw_frame(image, tracking[offset], matrix, team_of_track, frame, args.slots)
        if gt:
            draw_gt(image, frame, gt_labels, gt_first, strip_colors, prefix)
        if labels2 is not None:
            draw_second(image, frame, labels2, gt_first, colors2, gt_labels, name2)
        write(image)

    capture.release()
    release()
    print("frames {}..{}  ({:.1f}s)".format(args.start, args.start + args.frames - 1,
                                            args.frames / float(FPS)))
    print("  homografia no valida en {} frames".format(n_invalid))
    print("  balon no detectado en {} frames ({:.0f}%)".format(
        n_no_ball, 100.0 * n_no_ball / args.frames))
    print("  -> {}".format(out))


if __name__ == "__main__":
    main()
