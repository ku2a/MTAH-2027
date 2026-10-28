# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy",
#     "opencv-python-headless",
#     "imageio-ffmpeg",
#     "pandas",
#     "scikit-learn",
# ]
# ///
"""Render a 2D pitch tracking overlay video of an external match (Metrica Sports)
to verify that our model is not overfitting to the competition match (BAR-ATH).

Draws a top-down tactical pitch with:
  - Scaled pitch markings (105 x 68 m)
  - Home (Blue) and Away (Red) players with jersey slots
  - Ball with visible/lost status and nearest-player indicator
  - Prediction banner (H / A / D) and Event Ground Truth banner
  - 1-second border flash on predicted possession changes
  - Dual timeline strip (+-15 s) comparing predictions vs ground truth
  - Live HUD with match info, frame timestamps, and performance metrics

Usage:
    uv run scripts/overlay_metrica.py                      # 5 minutes (0..7499) of Game 1
    uv run scripts/overlay_metrica.py --start 2000 --frames 2500  # 100 s around first goal
    uv run scripts/overlay_metrica.py --game 2 --frames 7500      # 5 minutes of Game 2
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd

# Path setup
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

from common import pm  # noqa: E402
from deadlib import extend_only  # noqa: E402
from hmm3 import viterbi3  # noqa: E402
import make_submission as ms  # noqa: E402
from metrica_lib import PITCH, load_game, possession_codes  # noqa: E402

PITCH_L, PITCH_W = float(PITCH[0]), float(PITCH[1])  # 105.0, 68.0 m
FPS = 25

# Visual settings
CANVAS_W, CANVAS_H = 1920, 1080
SCALE = 12.0  # pixels per meter
PITCH_PX_W = int(round(PITCH_L * SCALE))  # 1260
PITCH_PX_H = int(round(PITCH_W * SCALE))  # 816
PITCH_X0 = (CANVAS_W - PITCH_PX_W) // 2   # 330
PITCH_Y0 = 145                            # leaves 145px top, 119px bottom

# Colors (BGR)
COLOR = {0: (235, 110, 40), 1: (50, 50, 235)}       # 0: Home (Blue), 1: Away (Red)
COLOR_BALL = (60, 240, 255)                          # Ball (Yellow)
GT_COLOR = {
    "H": (235, 110, 40),
    "A": (50, 50, 235),
    "D": (170, 170, 170),
    "X": (90, 90, 90),
}
GT_TEXT = {
    "H": "HOME BALL (H)",
    "A": "AWAY BALL (A)",
    "D": "DEAD BALL (D)",
    "X": "NO LABEL (X)",
}

CODE_TO_CHAR = {0: "H", 1: "A", 2: "D", 3: "X"}
STRIP_SECONDS = 15
FLASH_FRAMES = FPS


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def sig(x):
    return 1 / (1 + np.exp(-x))


def get_game_data_and_predictions(gid, variant="ball+free"):
    """Load Metrica game tracking, GT possession codes, and model predictions."""
    g = load_game(gid)
    gt_codes = possession_codes(g)
    n_frames = len(g.period)

    # Load precomputed probabilities or compute them
    out_dir = os.path.join(ROOT, "out", "explore")
    game_npz = os.path.join(out_dir, f"exp026_game{gid}.npz")
    probs_npz = os.path.join(out_dir, f"exp026_probs_game{gid}.npz")
    pdead_npz = os.path.join(out_dir, "exp026_pdead.npz")

    if not (os.path.exists(game_npz) and os.path.exists(probs_npz) and os.path.exists(pdead_npz)):
        raise RuntimeError(
            f"Precomputed features/probabilities not found for game {gid}. "
            f"Please run scripts/explore/exp026_v5.py first to generate them."
        )

    z = np.load(game_npz)
    c = np.load(probs_npz)
    zd = np.load(pdead_npz)

    periods = [tuple(map(int, p)) for p in z["periods"]]
    native = np.isfinite(g.ball[:, 0])
    bx, by = g.ball[:, 0], g.ball[:, 1]
    with np.errstate(invalid="ignore"):
        ball_out = (
            (bx < -ms.OUT_MARGIN)
            | (bx > PITCH_L + ms.OUT_MARGIN)
            | (by < -ms.OUT_MARGIN)
            | (by > PITCH_W + ms.OUT_MARGIN)
        )

    prior = 0.5
    if variant == "ball+free":
        pv = sig(logit(c["p_ball"]) + logit(c["p_free"]) - logit(prior))
    elif variant == "v3":
        pv = c["p_both"]
    else:
        pv = c["p_free"]

    pt = np.where(native, pv, c["p_free"])
    p_dead = zd[f"g{gid}"]

    # Joint HMM decoding
    out = native & ball_out
    s_ = pd.Series(out)
    out &= s_.groupby(s_.ne(s_.shift()).cumsum()).transform("size").values >= FPS // 2
    pred_codes = np.full(n_frames, 3, np.int8)
    kw = dict(temp_t=0.85, **ms.D_PARAMS)
    for a, b in periods:
        first = viterbi3(pt[a:b], p_dead[a:b], prior, ms.PRIOR_D, **kw)
        force = extend_only(out[a:b], first == 2, 5 * FPS)
        pred_codes[a:b] = viterbi3(pt[a:b], p_dead[a:b], prior, ms.PRIOR_D, force_dead=force, **kw)

    return g, gt_codes, pred_codes


def create_pitch_background():
    """Create a high-resolution base pitch canvas with grass turf and regulation markings."""
    img = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    # Background slate
    img[:] = (24, 28, 24)

    # Pitch turf with alternating lawn stripes
    n_stripes = 10
    stripe_w = PITCH_PX_W / n_stripes
    for i in range(n_stripes):
        c = (38, 108, 48) if i % 2 == 0 else (34, 98, 42)
        sx0 = int(round(PITCH_X0 + i * stripe_w))
        sx1 = int(round(PITCH_X0 + (i + 1) * stripe_w))
        cv2.rectangle(img, (sx0, PITCH_Y0), (sx1, PITCH_Y0 + PITCH_PX_H), c, -1)

    line_color = (245, 245, 245)
    # Pitch boundary line
    cv2.rectangle(img, (PITCH_X0, PITCH_Y0), (PITCH_X0 + PITCH_PX_W, PITCH_Y0 + PITCH_PX_H), line_color, 2)

    # Halfway line
    mid_x = PITCH_X0 + PITCH_PX_W // 2
    mid_y = PITCH_Y0 + PITCH_PX_H // 2
    cv2.line(img, (mid_x, PITCH_Y0), (mid_x, PITCH_Y0 + PITCH_PX_H), line_color, 2)

    # Center circle (radius 9.15m) & center spot
    r_circle = int(round(9.15 * SCALE))
    cv2.circle(img, (mid_x, mid_y), r_circle, line_color, 2, cv2.LINE_AA)
    cv2.circle(img, (mid_x, mid_y), 4, line_color, -1, cv2.LINE_AA)

    # Penalty areas (16.5m depth, 40.32m width)
    box_d = int(round(16.5 * SCALE))
    box_w = int(round(40.32 * SCALE))
    box_y0 = int(round(mid_y - box_w / 2))
    box_y1 = int(round(mid_y + box_w / 2))
    cv2.rectangle(img, (PITCH_X0, box_y0), (PITCH_X0 + box_d, box_y1), line_color, 2)
    cv2.rectangle(img, (PITCH_X0 + PITCH_PX_W - box_d, box_y0), (PITCH_X0 + PITCH_PX_W, box_y1), line_color, 2)

    # Goal areas (5.5m depth, 18.32m width)
    gbox_d = int(round(5.5 * SCALE))
    gbox_w = int(round(18.32 * SCALE))
    gbox_y0 = int(round(mid_y - gbox_w / 2))
    gbox_y1 = int(round(mid_y + gbox_w / 2))
    cv2.rectangle(img, (PITCH_X0, gbox_y0), (PITCH_X0 + gbox_d, gbox_y1), line_color, 2)
    cv2.rectangle(img, (PITCH_X0 + PITCH_PX_W - gbox_d, gbox_y0), (PITCH_X0 + PITCH_PX_W, gbox_y1), line_color, 2)

    # Penalty spots (11.0m from goal line)
    spot_lx = int(round(PITCH_X0 + 11.0 * SCALE))
    spot_rx = int(round(PITCH_X0 + PITCH_PX_W - 11.0 * SCALE))
    cv2.circle(img, (spot_lx, mid_y), 4, line_color, -1, cv2.LINE_AA)
    cv2.circle(img, (spot_rx, mid_y), 4, line_color, -1, cv2.LINE_AA)

    # Penalty arcs (9.15m radius centered at penalty spots outside the box)
    cv2.ellipse(img, (spot_lx, mid_y), (r_circle, r_circle), 0, -53, 53, line_color, 2, cv2.LINE_AA)
    cv2.ellipse(img, (spot_rx, mid_y), (r_circle, r_circle), 0, 127, 233, line_color, 2, cv2.LINE_AA)

    # Goals (outside pitch)
    goal_w = int(round(7.32 * SCALE))
    goal_d = 22
    goal_y0 = int(round(mid_y - goal_w / 2))
    goal_y1 = int(round(mid_y + goal_w / 2))
    cv2.rectangle(img, (PITCH_X0 - goal_d, goal_y0), (PITCH_X0, goal_y1), (200, 200, 200), 2)
    cv2.rectangle(img, (PITCH_X0 + PITCH_PX_W, goal_y0), (PITCH_X0 + PITCH_PX_W + goal_d, goal_y1), (200, 200, 200), 2)

    return img


def draw_frame(
    canvas,
    base_pitch,
    g,
    frame_idx,
    pred_labels,
    gt_labels,
    window_start,
    metrics_summary,
    gid,
):
    """Draw tracking entities, HUD, banners, change flash and timeline strip for frame_idx."""
    np.copyto(canvas, base_pitch)

    xy = g.xy[frame_idx]      # (S, 2)
    ball = g.ball[frame_idx]  # (2,)
    team = g.team             # (S,)

    # 1. Players
    valid_mask = np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])
    active_indices = np.flatnonzero(valid_mask)

    px = np.round(PITCH_X0 + xy[:, 0] * SCALE).astype(int)
    py = np.round(PITCH_Y0 + xy[:, 1] * SCALE).astype(int)

    # Nearest player to ball
    nearest_idx = None
    min_dist = float("inf")
    ball_valid = np.isfinite(ball[0]) and np.isfinite(ball[1])

    if ball_valid and len(active_indices) > 0:
        dists = np.hypot(xy[active_indices, 0] - ball[0], xy[active_indices, 1] - ball[1])
        argmin = np.argmin(dists)
        nearest_idx = active_indices[argmin]
        min_dist = dists[argmin]

    for idx in active_indices:
        t = int(team[idx])
        cx, cy = px[idx], py[idx]
        # Circle outline + fill
        cv2.circle(canvas, (cx, cy), 13, (15, 15, 15), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 11, COLOR[t], -1, cv2.LINE_AA)

        # Player jersey number
        p_num = (idx + 1) if t == 0 else (idx - 14 + 1)
        num_str = str(p_num)
        (tw, th), _ = cv2.getTextSize(num_str, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        cv2.putText(
            canvas,
            num_str,
            (cx - tw // 2, cy + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Nearest player highlight ring
    if nearest_idx is not None:
        cx, cy = px[nearest_idx], py[nearest_idx]
        cv2.circle(canvas, (cx, cy), 19, (255, 255, 255), 2, cv2.LINE_AA)

    # 2. Ball
    if ball_valid:
        bx = int(round(PITCH_X0 + ball[0] * SCALE))
        by = int(round(PITCH_Y0 + ball[1] * SCALE))
        # Halo + core
        cv2.circle(canvas, (bx, by), 9, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(canvas, (bx, by), 7, COLOR_BALL, -1, cv2.LINE_AA)
        cv2.line(canvas, (bx - 14, by), (bx - 9, by), COLOR_BALL, 2, cv2.LINE_AA)
        cv2.line(canvas, (bx + 9, by), (bx + 14, by), COLOR_BALL, 2, cv2.LINE_AA)
        cv2.line(canvas, (bx, by - 14), (bx, by - 9), COLOR_BALL, 2, cv2.LINE_AA)
        cv2.line(canvas, (bx, by + 9), (bx, by + 14), COLOR_BALL, 2, cv2.LINE_AA)

        if nearest_idx is not None:
            # Dashed line from ball to nearest player
            cv2.line(canvas, (bx, by), (px[nearest_idx], py[nearest_idx]), (255, 255, 255), 1, cv2.LINE_AA)

    # 3. Possession Banners (Top Center)
    curr_pred = pred_labels[frame_idx]
    curr_gt = gt_labels[frame_idx]

    pred_color = GT_COLOR.get(curr_pred, (150, 150, 150))
    gt_color = GT_COLOR.get(curr_gt, (150, 150, 150))

    # PRED Banner
    pred_txt = f"PRED: {GT_TEXT.get(curr_pred, curr_pred)}"
    (pw, ph), _ = cv2.getTextSize(pred_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
    # GT Banner
    gt_txt = f"GT: {GT_TEXT.get(curr_gt, curr_gt)}"
    (gw, gh), _ = cv2.getTextSize(gt_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)

    total_banner_w = pw + gw + 90
    b_x0 = (CANVAS_W - total_banner_w) // 2

    # Draw Pred Box
    cv2.rectangle(canvas, (b_x0, 14), (b_x0 + pw + 30, 14 + ph + 24), pred_color, -1)
    cv2.rectangle(canvas, (b_x0, 14), (b_x0 + pw + 30, 14 + ph + 24), (0, 0, 0), 2)
    cv2.putText(
        canvas,
        pred_txt,
        (b_x0 + 15, 14 + ph + 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Draw GT Box
    gt_box_x0 = b_x0 + pw + 50
    cv2.rectangle(canvas, (gt_box_x0, 14), (gt_box_x0 + gw + 30, 14 + gh + 24), gt_color, -1)
    cv2.rectangle(canvas, (gt_box_x0, 14), (gt_box_x0 + gw + 30, 14 + gh + 24), (0, 0, 0), 2)
    cv2.putText(
        canvas,
        gt_txt,
        (gt_box_x0 + 15, 14 + gh + 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Match / Diff badge in between
    is_match = (curr_pred == curr_gt)
    status_txt = "MATCH" if is_match else "DIFF"
    status_bg = (35, 160, 45) if is_match else (30, 70, 210)
    cv2.rectangle(canvas, (b_x0 + pw + 33, 20), (gt_box_x0 - 5, 20 + 26), status_bg, -1)
    cv2.putText(
        canvas,
        status_txt,
        (b_x0 + pw + 35, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    # 4. Flash frame border for FLASH_FRAMES (1 s) after a prediction change
    for back in range(1, FLASH_FRAMES + 1):
        if frame_idx - back < 0:
            break
        prev_pred = pred_labels[frame_idx - back]
        if prev_pred != curr_pred:
            cv2.rectangle(canvas, (0, 0), (CANVAS_W - 1, CANVAS_H - 1), pred_color, 10)
            change_str = f"PRED CHANGE: {prev_pred} -> {curr_pred}"
            (cw, _), _ = cv2.getTextSize(change_str, cv2.FONT_HERSHEY_SIMPLEX, 0.78, 2)
            cv2.putText(
                canvas,
                change_str,
                ((CANVAS_W - cw) // 2, 78),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.78,
                (0, 0, 0),
                5,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                change_str,
                ((CANVAS_W - cw) // 2, 78),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.78,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            break

    # 5. Top-Left HUD
    hud = canvas[10:135, 20:315]
    overlay = hud.copy()
    cv2.rectangle(overlay, (0, 0), (295, 125), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, hud, 0.35, 0, hud)
    cv2.rectangle(canvas, (20, 10), (315, 135), (80, 80, 80), 1)

    sec = frame_idx / float(FPS)
    time_str = f"Frame {frame_idx:06d}  {int(sec // 60):02d}:{int(sec % 60):02d}.{int(round(sec % 1 * 100)):02d}"
    cv2.putText(canvas, time_str, (32, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    n_home = int(np.sum(valid_mask & (team == 0)))
    n_away = int(np.sum(valid_mask & (team == 1)))
    cv2.circle(canvas, (38, 56), 6, COLOR[0], -1)
    cv2.putText(canvas, f"Home (H): {n_home}", (52, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR[0], 1, cv2.LINE_AA)
    cv2.circle(canvas, (170, 56), 6, COLOR[1], -1)
    cv2.putText(canvas, f"Away (A): {n_away}", (184, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR[1], 1, cv2.LINE_AA)

    ball_status = "Visible" if ball_valid else "OUT/LOST"
    ball_c = COLOR_BALL if ball_valid else (90, 90, 240)
    cv2.circle(canvas, (38, 82), 6, ball_c, -1)
    ball_pos_str = f"Ball: {ball_status}" + (f" ({ball[0]:.1f}, {ball[1]:.1f})m" if ball_valid else "")
    cv2.putText(canvas, ball_pos_str, (52, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.46, ball_c, 1, cv2.LINE_AA)

    if nearest_idx is not None:
        t_str = "H" if team[nearest_idx] == 0 else "A"
        p_num = (nearest_idx + 1) if team[nearest_idx] == 0 else (nearest_idx - 14 + 1)
        near_str = f"Nearest: Team {t_str} #{p_num} ({min_dist:.1f} m)"
        cv2.putText(
            canvas,
            near_str,
            (32, 114),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            GT_COLOR[t_str],
            1,
            cv2.LINE_AA,
        )

    # 6. Top-Right HUD: Out-of-domain match info & Model Generalization Stats
    rhud = canvas[10:135, 1605:1900]
    roverlay = rhud.copy()
    cv2.rectangle(roverlay, (0, 0), (295, 125), (0, 0, 0), -1)
    cv2.addWeighted(roverlay, 0.65, rhud, 0.35, 0, rhud)
    cv2.rectangle(canvas, (1605, 10), (1900, 135), (80, 80, 80), 1)

    cv2.putText(
        canvas,
        f"TEST MATCH: Metrica Game {gid}",
        (1618, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (100, 220, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Model: v4 (Joint HMM + Metrica D)",
        (1618, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Window MacroF1: {metrics_summary.get('macro_f1', 0):.3f}",
        (1618, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (200, 255, 200),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Window SpellF1: {metrics_summary.get('spell_f1', 0):.3f}",
        (1618, 102),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (200, 255, 200),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Window Accuracy: {metrics_summary.get('acc', 0):.1%}",
        (1618, 124),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 230, 150),
        1,
        cv2.LINE_AA,
    )

    # 7. Dual Timeline Strip (+-15 s) at bottom
    span = STRIP_SECONDS * FPS
    left, right = 160, CANVAS_W - 160
    top_pred = CANVAS_H - 68
    top_gt = CANVAS_H - 44
    bar_h = 18

    # Labels for the timeline window
    cols = np.linspace(frame_idx - span, frame_idx + span, right - left).round().astype(int)
    inside = (cols >= 0) & (cols < len(pred_labels))

    # PRED strip
    pred_strip = np.full((right - left, 3), 40, dtype=np.uint8)
    for c_i, f_val in enumerate(cols):
        if inside[c_i]:
            lbl = pred_labels[f_val]
            pred_strip[c_i] = GT_COLOR.get(lbl, (40, 40, 40))
    canvas[top_pred:top_pred + bar_h, left:right] = pred_strip[None, :, :]
    cv2.rectangle(canvas, (left, top_pred), (right, top_pred + bar_h), (0, 0, 0), 1)

    # GT strip
    gt_strip = np.full((right - left, 3), 40, dtype=np.uint8)
    for c_i, f_val in enumerate(cols):
        if inside[c_i]:
            lbl = gt_labels[f_val]
            gt_strip[c_i] = GT_COLOR.get(lbl, (40, 40, 40))
    canvas[top_gt:top_gt + bar_h, left:right] = gt_strip[None, :, :]
    cv2.rectangle(canvas, (left, top_gt), (right, top_gt + bar_h), (0, 0, 0), 1)

    # Strip Labels on the left
    cv2.putText(canvas, "PRED", (left - 54, top_pred + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(canvas, "GT", (left - 36, top_gt + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)

    # Second ticks
    for second in range(-STRIP_SECONDS, STRIP_SECONDS + 1, 5):
        tick = left + int((second + STRIP_SECONDS) / (2.0 * STRIP_SECONDS) * (right - left))
        cv2.line(canvas, (tick, top_gt + bar_h), (tick, top_gt + bar_h + 5), (255, 255, 255), 1)
        s_text = f"{second:+d}s" if second != 0 else "NOW"
        (tw, _), _ = cv2.getTextSize(s_text, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.putText(
            canvas,
            s_text,
            (tick - tw // 2, top_pred - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Central cursor line (NOW)
    mid_cursor = (left + right) // 2
    cv2.line(canvas, (mid_cursor, top_pred - 4), (mid_cursor, top_gt + bar_h + 4), (255, 255, 255), 2)

    return canvas


def open_writer(path, size, fps=FPS):
    """Write H.264 mp4 via imageio-ffmpeg."""
    import imageio_ffmpeg

    stream = imageio_ffmpeg.write_frames(
        path,
        size,
        fps=fps,
        codec="libx264",
        pix_fmt_in="bgr24",
        macro_block_size=1,
        output_params=["-crf", "20", "-preset", "fast"],
    )
    stream.send(None)
    return (lambda image: stream.send(image.tobytes())), stream.close


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--game", type=int, default=1, choices=[1, 2, 3], help="Metrica game id (1, 2, 3)")
    parser.add_argument("--start", type=int, default=0, help="starting frame")
    parser.add_argument("--frames", type=int, default=7500, help="number of frames (7500 = 5 min at 25 fps)")
    parser.add_argument("--out", default=None, help="output mp4 path")
    parser.add_argument("--variant", default="ball+free", choices=["ball+free", "v3", "free"], help="model variant")
    args = parser.parse_args()

    print(f"Loading Metrica Game {args.game} and running pipeline ({args.variant})...")
    g, gt_codes, pred_codes = get_game_data_and_predictions(args.game, args.variant)

    n_total = len(g.period)
    start_frame = max(0, min(args.start, n_total - 1))
    end_frame = min(start_frame + args.frames, n_total)
    num_frames = end_frame - start_frame

    gt_labels = [CODE_TO_CHAR[c] for c in gt_codes]
    pred_labels = [CODE_TO_CHAR[c] for c in pred_codes]

    # Compute window evaluation metrics for HUD display
    window_gt = gt_codes[start_frame:end_frame]
    window_pred = pred_codes[start_frame:end_frame]
    metrics = pm.evaluate(window_gt, window_pred)
    acc = float(np.mean(window_gt == window_pred))
    macro_f1 = float(metrics["macro_f1"])
    spell_f1 = float(metrics["spell_f1_mean"])

    metrics_summary = {
        "acc": acc,
        "macro_f1": macro_f1,
        "spell_f1": spell_f1,
    }

    print(f"\nWindow [{start_frame}..{end_frame - 1}] ({num_frames / FPS:.1f} s = {num_frames / (FPS * 60):.2f} min):")
    print(f"  Frame Accuracy: {acc:.1%}")
    print(f"  Macro F1:       {macro_f1:.3f}")
    print(f"  Spell F1:       {spell_f1:.3f}")
    print(f"  GT Spells:      {metrics['n_gt_spells']}")
    print(f"  Pred Spells:    {metrics['n_pred_spells']}")

    out_path = args.out or os.path.join(
        ROOT,
        "out",
        f"overlay_metrica_game{args.game}_{start_frame}_{end_frame - 1}.mp4",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    print(f"\nRendering {num_frames} frames to {out_path}...")
    base_pitch = create_pitch_background()
    canvas = np.empty((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)

    write, release = open_writer(out_path, (CANVAS_W, CANVAS_H), fps=FPS)

    t0 = time.time()
    last_print = t0
    for idx, f in enumerate(range(start_frame, end_frame)):
        draw_frame(
            canvas,
            base_pitch,
            g,
            f,
            pred_labels,
            gt_labels,
            start_frame,
            metrics_summary,
            args.game,
        )
        write(canvas)

        now = time.time()
        if now - last_print >= 2.0 or idx == num_frames - 1:
            fps_render = (idx + 1) / (now - t0)
            percent = 100.0 * (idx + 1) / num_frames
            eta = (num_frames - (idx + 1)) / fps_render if fps_render > 0 else 0
            print(
                f"  [{percent:5.1f}%] {idx + 1}/{num_frames} frames "
                f"({fps_render:5.1f} fps, ETA {eta:4.1f}s)",
                flush=True,
            )
            last_print = now

    release()
    total_time = time.time() - t0
    file_size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(
        f"\nDone! Rendered {num_frames} frames in {total_time:.1f}s "
        f"({num_frames / total_time:.1f} fps). Output: {out_path} ({file_size_mb:.1f} MB)"
    )


if __name__ == "__main__":
    main()
