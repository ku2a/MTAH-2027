# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy",
#     "pandas",
#     "opencv-python-headless",
#     "ultralytics",
# ]
# ///
"""RV14 / exp-044: go / no-go pilot for a local ball detector on the tactical video.

A pretrained COCO detector (class 32, "sports ball") is run on ~1 frame/s of the graded
halves. Two sample sets:
  A  calibration: the provider ball is visible -> compare detections with it (metres / px).
  B  gaps: the provider ball is missing -> how often is there a plausible detection?

Only aggregate statistics are printed (competition rule: no raw rows to a cloud LLM).
Per-frame candidates are saved to out/explore/rv14/cands_<tag>.npz and are never printed.

Stages:
    uv run scripts/rv14_ball_detector_pilot.py --stage bench  --tag s1280t   # speed on 50 frames
    uv run scripts/rv14_ball_detector_pilot.py --stage detect --tag s1280t   # full run
    uv run scripts/rv14_ball_detector_pilot.py --stage analyze --tag s1280t  # aggregates
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from mtah_2027 import atd  # noqa: E402

OUT = os.path.join(ROOT, "out", "explore", "rv14")
VIDEO = os.path.join(ROOT, "data", "BAR-ATH_tactical-001.mp4")
SUBMISSION = os.path.join(ROOT, "out", "submission", "submission_v4.csv")
HALVES = [(11185, 90652), (110808, 190198)]  # graded video frames, half-open (DATA.md)
FIELD = atd.CAMPO.astype(np.float64)  # metres per normalised unit (x, y)
BALL_CLASS = 32
STEP = 25  # 1 frame/s at 25 fps
W_IMG, H_IMG = 1920, 1080


# ---------------------------------------------------------------- data ----------
def load_homographies():
    path = os.path.join(atd.source_dir("tactical"), "BAR-ATH_tactical_homography.csv")
    t = pd.read_csv(path)
    if not np.array_equal(t["frame"].values, np.arange(len(t))):
        raise ValueError("homography frames are not 0..n-1")
    m = t[[f"h{r}{c}" for r in range(3) for c in range(3)]].values.reshape(-1, 3, 3)
    return m, t["valid"].values.astype(bool)


def load_labels():
    s = pd.read_csv(SUBMISSION)
    lab = np.full(200000, "", dtype=object)
    lab[s["frame"].values] = s["label"].values
    return lab


def graded_mask(n):
    g = np.zeros(n, bool)
    for a, b in HALVES:
        g[a:b] = True
    return g


def sample_frames(tr, n_a, n_b, seed=0):
    """1 frame/s grid inside the graded halves, split into A (ball visible) / B (missing)."""
    grid = np.concatenate([np.arange(a, b, STEP) for a, b in HALVES])
    vis = tr.balon_visible[grid]
    rng = np.random.default_rng(seed)
    a = grid[vis]
    b = grid[~vis]
    a = np.sort(rng.choice(a, min(n_a, len(a)), replace=False))
    b = np.sort(rng.choice(b, min(n_b, len(b)), replace=False))
    return a, b, len(grid), int(vis.sum())


# ---------------------------------------------------------------- video ----------
class FrameReader:
    """Frame-accurate random access (verified: seek == sequential decode, pixel-exact)."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        self.pos = -1  # index of the last frame returned

    def get(self, f):
        gap = f - self.pos
        if 0 < gap <= 80:
            for _ in range(gap - 1):
                self.cap.grab()
        else:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = self.cap.read()
        if not ok:
            raise RuntimeError("cannot read frame %d" % f)
        self.pos = f
        return img


def tiles_for(grid):
    """Overlapping tile boxes (x0, y0, x1, y1) covering the 1920x1080 frame."""
    if grid == (1, 1):
        return [(0, 0, W_IMG, H_IMG)]
    nx, ny = grid
    tw = int(np.ceil(W_IMG / nx * 1.1))
    th = int(np.ceil(H_IMG / ny * 1.1))
    xs = np.linspace(0, W_IMG - tw, nx).round().astype(int)
    ys = np.linspace(0, H_IMG - th, ny).round().astype(int)
    return [(x, y, x + tw, y + th) for y in ys for x in xs]


def detect(model, img, tiles, imgsz, conf, topk, ball_class=BALL_CLASS):
    crops = [img[y0:y1, x0:x1] for x0, y0, x1, y1 in tiles]
    res = model.predict(crops, imgsz=imgsz, conf=conf, classes=[ball_class], quantize=16,
                        verbose=False, max_det=topk, device=0)
    rows = []
    for (x0, y0, _, _), r in zip(tiles, res):
        if r.boxes is None or len(r.boxes) == 0:
            continue
        b = r.boxes.xywh.cpu().numpy()
        c = r.boxes.conf.cpu().numpy()
        for (cx, cy, w, h), cc in zip(b, c):
            rows.append((cc, cx + x0, cy + y0, w, h))
    if not rows:
        return np.zeros((0, 5))
    rows = np.array(rows)
    rows = rows[np.argsort(-rows[:, 0])]
    # cross-tile duplicate suppression: keep the most confident within 10 px
    keep = []
    for r in rows:
        if all(np.hypot(r[1] - k[1], r[2] - k[2]) > 10 for k in keep):
            keep.append(r)
        if len(keep) >= topk:
            break
    return np.array(keep)


def load_model(name):
    from ultralytics import YOLO
    wdir = os.path.join(OUT, "weights")
    os.makedirs(wdir, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(wdir)  # ultralytics downloads official weights into the cwd
    try:
        model = YOLO(name)
    finally:
        os.chdir(cwd)
    return model


def run_detection(args, frames, out_path):
    import torch
    model = load_model(args.model)
    tiles = tiles_for(tuple(int(v) for v in args.grid.split("x")))
    reader = FrameReader(VIDEO)
    recs = []
    t0 = time.time()
    t_read = t_inf = 0.0
    for i, f in enumerate(frames):
        ta = time.time()
        img = reader.get(int(f))
        tb = time.time()
        d = detect(model, img, tiles, args.imgsz, args.conf, args.topk, args.ball_class)
        tc = time.time()
        t_read += tb - ta
        t_inf += tc - tb
        for row in d:
            recs.append((f, *row))
        if (i + 1) % 250 == 0:
            el = time.time() - t0
            print("  %d/%d frames  %.2f s/frame  eta %.1f min" %
                  (i + 1, len(frames), el / (i + 1), el / (i + 1) * (len(frames) - i - 1) / 60),
                  flush=True)
    el = time.time() - t0
    recs = np.array(recs, dtype=np.float64).reshape(-1, 6)
    np.savez(out_path, frames=np.asarray(frames), cands=recs)
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    vram = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0
    return dict(n=len(frames), sec=el, s_per_frame=el / len(frames), read=t_read / len(frames),
                infer=t_inf / len(frames), tiles=len(tiles), max_rss_mb=rss, max_vram_mb=vram,
                n_cands=len(recs))


# ---------------------------------------------------------------- analysis -------
def to_pitch(Hm, px, py):
    """Image pixel -> normalised pitch coordinates via the inverse homography."""
    p = np.linalg.solve(Hm, np.array([px, py, 1.0]))
    return p[0] / p[2], p[1] / p[2]


def to_image(Hm, x, y):
    p = Hm @ np.array([x, y, 1.0])
    return p[0] / p[2], p[1] / p[2]


def enrich(cands, tr, H, Hvalid):
    """Per candidate: pitch position (m), plausibility, distance to provider ball (m, px)."""
    n = len(cands)
    out = dict(frame=cands[:, 0].astype(int), conf=cands[:, 1], px=cands[:, 2], py=cands[:, 3],
               xm=np.full(n, np.nan), ym=np.full(n, np.nan), dball_m=np.full(n, np.nan),
               dball_px=np.full(n, np.nan), dplayer_m=np.full(n, np.nan))
    for i in range(n):
        f = out["frame"][i]
        if not Hvalid[f]:
            continue
        x, y = to_pitch(H[f], out["px"][i], out["py"][i])
        out["xm"][i], out["ym"][i] = x * FIELD[0], y * FIELD[1]
        pl = tr.xy[f]
        ok = np.isfinite(pl[:, 0])
        if ok.any():
            d = np.hypot((pl[ok, 0] - x) * FIELD[0], (pl[ok, 1] - y) * FIELD[1])
            out["dplayer_m"][i] = d.min()
        b = tr.balon[f]
        if np.isfinite(b[0]):
            out["dball_m"][i] = np.hypot((b[0] - x) * FIELD[0], (b[1] - y) * FIELD[1])
            bx, by = to_image(H[f], b[0], b[1])
            out["dball_px"][i] = np.hypot(bx - out["px"][i], by - out["py"][i])
    inside = ((out["xm"] > -2) & (out["xm"] < FIELD[0] + 2)
              & (out["ym"] > -2) & (out["ym"] < FIELD[1] + 2))
    out["plausible"] = inside & (out["dplayer_m"] < 15)
    return out


def best_per_frame(c, frames, thr, plausible_only):
    """For each frame: index of the most confident candidate >= thr (or -1)."""
    m = c["conf"] >= thr
    if plausible_only:
        m &= c["plausible"]
    best = {}
    for i in np.flatnonzero(m):  # candidates are sorted by conf within a frame
        f = c["frame"][i]
        if f not in best or c["conf"][i] > c["conf"][best[f]]:
            best[f] = i
    return np.array([best.get(f, -1) for f in frames])


def gap_runs(tr):
    """[(start, stop)] runs of missing provider ball inside the graded halves."""
    miss = ~tr.balon_visible & graded_mask(tr.n_frames)
    d = np.diff(np.r_[0, miss.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def analyze(tag, tr, H, Hvalid, labels, log):
    z = np.load(os.path.join(OUT, "cands_%s.npz" % tag))
    meta = json.load(open(os.path.join(OUT, "meta_%s.json" % tag)))
    frames, cands = z["frames"], z["cands"]
    c = enrich(cands, tr, H, Hvalid)
    vis = tr.balon_visible[frames]
    fa, fb = frames[vis], frames[~vis]
    log("== %s  model=%s grid=%s imgsz=%d conf>=%.3f topk=%d" % (
        tag, meta["model"], meta["grid"], meta["imgsz"], meta["conf"], meta["topk"]))
    log("speed: %.3f s/frame (read %.3f, inference %.3f), %d tiles, max RSS %.0f MB, VRAM %.0f MB"
        % (meta["speed"]["s_per_frame"], meta["speed"]["read"], meta["speed"]["infer"],
           meta["speed"]["tiles"], meta["speed"]["max_rss_mb"], meta["speed"]["max_vram_mb"]))
    log("frames: A (ball visible) %d, B (ball missing) %d; candidates %d (%.2f/frame)"
        % (len(fa), len(fb), len(cands), len(cands) / max(1, len(frames))))
    hv = Hvalid[frames]
    log("homography valid in %.1f%% of sampled frames" % (100 * hv.mean()))

    # where do candidates fall in the image (aggregate, coarse 4x4 grid)
    gx = np.clip((c["px"] / W_IMG * 4).astype(int), 0, 3)
    gy = np.clip((c["py"] / H_IMG * 4).astype(int), 0, 3)
    hist = np.zeros((4, 4), int)
    np.add.at(hist, (gy, gx), 1)
    log("candidate image-position histogram (rows top->bottom, %% of candidates):")
    for r in hist:
        log("   " + " ".join("%5.1f" % (100 * v / max(1, hist.sum())) for v in r))
    log("candidates plausible: %.1f%%; inside pitch+-2m: %.1f%%" % (
        100 * c["plausible"].mean(),
        100 * np.mean((c["xm"] > -2) & (c["xm"] < FIELD[0] + 2) & (c["ym"] > -2) & (c["ym"] < FIELD[1] + 2))))

    # ---- A: calibration
    log("\n-- A calibration (%d frames with provider ball)" % len(fa))
    inA = np.isin(c["frame"], fa)
    anyhit = {}
    for i in np.flatnonzero(inA & (c["dball_m"] < 2)):
        f = c["frame"][i]
        anyhit[f] = max(anyhit.get(f, 0), c["conf"][i])
    log("oracle: some candidate (conf>=%.2f) < 2 m from provider ball in %.1f%% of A frames"
        % (meta["conf"], 100 * len(anyhit) / max(1, len(fa))))
    hdr = ("thr", "plaus", "cover%", "prec<2m", "prec<5m", "rec<2m", "rec<5m", "med_m", "med_px")
    log("  %-5s %-5s %7s %7s %7s %7s %7s %7s %7s" % hdr)
    table = {}
    for plaus in (False, True):
        for thr in (0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5):
            if thr < meta["conf"] - 1e-9:
                continue
            bi = best_per_frame(c, fa, thr, plaus)
            has = bi >= 0
            dm = c["dball_m"][bi[has]]
            dp = c["dball_px"][bi[has]]
            prec2 = np.mean(dm < 2) if has.any() else np.nan
            prec5 = np.mean(dm < 5) if has.any() else np.nan
            rec2 = np.sum(dm < 2) / len(fa)
            rec5 = np.sum(dm < 5) / len(fa)
            table[(plaus, thr)] = prec2
            log("  %-5.2f %-5s %7.1f %7.1f %7.1f %7.1f %7.1f %7.2f %7.1f" % (
                thr, "yes" if plaus else "no", 100 * has.mean(), 100 * prec2, 100 * prec5,
                100 * rec2, 100 * rec5, np.nanmedian(dm) if has.any() else np.nan,
                np.nanmedian(dp) if has.any() else np.nan))
    # error of correct matches (how well a true hit localises)
    hits = c["dball_m"][inA & (c["dball_m"] < 2)]
    hitspx = c["dball_px"][inA & (c["dball_m"] < 2)]
    if len(hits):
        log("matched candidates (<2 m): error m p50/p90 = %.2f/%.2f, px p50/p90 = %.1f/%.1f" % (
            np.median(hits), np.percentile(hits, 90), np.median(hitspx), np.percentile(hitspx, 90)))
    # A split by public window share and by half-progress is not needed; split by live/dead label
    for name, sel in (("A live (v4 H/A)", np.isin(labels[fa], ["H", "A"])),
                      ("A dead (v4 D)", labels[fa] == "D")):
        bi = best_per_frame(c, fa[sel], 0.1, True)
        has = bi >= 0
        log("  %s n=%d: plausible best@0.10 cover %.1f%%, recall<2m %.1f%%" % (
            name, sel.sum(), 100 * has.mean(),
            100 * np.sum(c["dball_m"][bi[has]] < 2) / max(1, sel.sum())))

    # temporal alignment check: does the best candidate match the provider ball better at f+k?
    bi = best_per_frame(c, fa, 0.1, True)
    lag_line = []
    for k in (-25, -12, -6, -3, 0, 3, 6, 12, 25):
        ok = 0
        n_ok = 0
        for f, i in zip(fa, bi):
            g = f + k
            if i < 0 or not np.isfinite(tr.balon[g, 0]):
                continue
            n_ok += 1
            x, y = c["xm"][i] / FIELD[0], c["ym"][i] / FIELD[1]
            ok += np.hypot((tr.balon[g, 0] - x) * FIELD[0], (tr.balon[g, 1] - y) * FIELD[1]) < 2
        lag_line.append("%+d:%.1f" % (k, 100 * ok / max(1, n_ok)))
    log("lag check, %% best plausible@0.10 within 2 m of provider ball at f+k: " + " ".join(lag_line))
    # false-positive base rate: A frames where no candidate hits the ball (< 2 m) -- how often
    # is there still a plausible candidate? If gap rates in B are similar, they are mostly FPs.
    miss = np.array([f not in anyhit for f in fa])
    fp_line = []
    for thr in (0.05, 0.1, 0.2, 0.3, 0.5):
        if thr < meta["conf"] - 1e-9:
            continue
        b2 = best_per_frame(c, fa[miss], thr, True)
        fp_line.append("%.2f:%.1f" % (thr, 100 * (b2 >= 0).mean()))
    log("A frames where the detector misses the ball (n=%d): %% with a plausible (false) candidate"
        " >= thr: %s" % (miss.sum(), " ".join(fp_line)))

    # ---- B: gaps
    log("\n-- B gaps (%d frames without provider ball)" % len(fb))
    live = np.isin(labels[fb], ["H", "A"])
    dead = labels[fb] == "D"
    log("v4 split: live %d, dead %d" % (live.sum(), dead.sum()))
    log("  %-5s %9s %9s %9s %10s %10s" % ("thr", "all%", "live%", "dead%", "A-cover%", "A-prec<2m"))
    gap_rates = {}
    for thr in (0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5):
        if thr < meta["conf"] - 1e-9:
            continue
        bi = best_per_frame(c, fb, thr, True)
        has = bi >= 0
        ba = best_per_frame(c, fa, thr, True)
        gap_rates[thr] = has[live].mean()
        log("  %-5.2f %9.1f %9.1f %9.1f %10.1f %10.1f" % (
            thr, 100 * has.mean(), 100 * has[live].mean(), 100 * has[dead].mean(),
            100 * (ba >= 0).mean(), 100 * table.get((True, thr), np.nan)))
    pb = c["conf"][np.isin(c["frame"], fb) & c["plausible"]]
    pa = c["conf"][inA & (c["dball_m"] < 2)]
    if len(pb):
        log("conf of plausible candidates in B: p50/p75/p90/p99 = %s" %
            np.percentile(pb, [50, 75, 90, 99]).round(3).tolist())
    if len(pa):
        log("conf of true hits (<2 m) in A:      p50/p75/p90/p99 = %s" %
            np.percentile(pa, [50, 75, 90, 99]).round(3).tolist())

    # per gap
    runs = gap_runs(tr)
    log("\nper gap (provider gaps in graded halves: %d)" % len(runs))
    for thr in (0.05, 0.1, 0.2, 0.3):
        if thr < meta["conf"] - 1e-9:
            continue
        bi = best_per_frame(c, fb, thr, True)
        hasf = dict(zip(fb.tolist(), (bi >= 0).tolist()))
        n_s = n_ok = n_live = n_live_ok = 0
        for a, b in runs:
            fs = [f for f in fb if a <= f < b]
            if len(fs) < 3:
                continue
            frac = np.mean([hasf[f] for f in fs])
            n_s += 1
            n_ok += frac >= 0.3
            lv = np.mean(np.isin(labels[a:b], ["H", "A"])) >= 0.5
            n_live += lv
            n_live_ok += lv and frac >= 0.3
        log("  thr %.2f: gaps with >=3 samples %d; >=30%% sampled frames plausible: %d (%.1f%%);"
            " mostly-live gaps %d -> %d (%.1f%%)" % (thr, n_s, n_ok, 100 * n_ok / max(1, n_s),
                                                     n_live, n_live_ok, 100 * n_live_ok / max(1, n_live)))

    # ---- decision
    log("\n-- pre-registered decision (precision = best plausible candidate < 2 m in A)")
    go = False
    for thr in sorted(gap_rates):
        p = table.get((True, thr), np.nan)
        ok = (p >= 0.8) and (gap_rates[thr] >= 0.3)
        go |= ok
        log("  thr %.2f: precision %.1f%% (>=80?) live-gap plausible %.1f%% (>=30?) -> %s" % (
            thr, 100 * p, 100 * gap_rates[thr], "GO" if ok else "no"))
    log("DECISION: %s" % ("GO" if go else "NO-GO"))
    return go


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["bench", "detect", "analyze", "all"], default="all")
    ap.add_argument("--tag", default="s1280t")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--grid", default="3x2", help="tiles nx x ny (1x1 = full frame)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.01)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--ball-class", type=int, default=BALL_CLASS,
                    help="32 for COCO; 0 for the single-class roboflow/sports ball model")
    ap.add_argument("--n-a", type=int, default=1200)
    ap.add_argument("--n-b", type=int, default=2600)
    ap.add_argument("--bench-n", type=int, default=50)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "run.txt"), "a")

    def log(s=""):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    tr = atd.load()
    a, b, n_grid, n_vis = sample_frames(tr, args.n_a, args.n_b)
    meta = dict(model=args.model, grid=args.grid, imgsz=args.imgsz, conf=args.conf, topk=args.topk)

    if args.stage == "bench":
        rng = np.random.default_rng(1)
        fr = np.sort(np.r_[rng.choice(a, args.bench_n // 2, replace=False),
                           rng.choice(b, args.bench_n - args.bench_n // 2, replace=False)])
        meta["speed"] = run_detection(args, fr, os.path.join(OUT, "cands_%s.npz" % args.tag))
        json.dump(meta, open(os.path.join(OUT, "meta_%s.json" % args.tag), "w"))
        log("bench %s: %s" % (args.tag, json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                                    for k, v in meta["speed"].items()})))
        return
    if args.stage in ("detect", "all"):
        log("sampling: 1 fps grid %d frames (ball visible %d); A=%d, B=%d" % (n_grid, n_vis, len(a), len(b)))
        fr = np.sort(np.r_[a, b])
        meta["speed"] = run_detection(args, fr, os.path.join(OUT, "cands_%s.npz" % args.tag))
        json.dump(meta, open(os.path.join(OUT, "meta_%s.json" % args.tag), "w"))
    if args.stage in ("analyze", "all"):
        H, Hvalid = load_homographies()
        analyze(args.tag, tr, H, Hvalid, load_labels(), log)


if __name__ == "__main__":
    main()
