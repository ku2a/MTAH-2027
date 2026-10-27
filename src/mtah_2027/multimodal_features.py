"""Local frozen VideoMAE + AST features on the tactical timeline.

The field mask weights output tokens; it does not black out the encoder input,
and is not the random reconstruction mask used during MAE pretraining.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "out" / "multimodal"


def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def audit():
    import torch
    info = {"torch": torch.__version__, "cuda": torch.cuda.is_available(), "videos": {}}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    for source in ("tactical", "broadcast"):
        path = ROOT / "raw" / source / f"BAR-ATH_{source}.mp4"
        cap = cv2.VideoCapture(str(path))
        probe = subprocess.run([ffmpeg(), "-hide_banner", "-i", str(path)],
                               capture_output=True, text=True)
        info["videos"][source] = {"exists": path.exists(), "bytes": path.stat().st_size,
            "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "fps": cap.get(cv2.CAP_PROP_FPS), "has_audio": "Audio:" in probe.stderr}
        cap.release()
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "audit.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


def read_exact(stream, n):
    chunks = []
    left = n
    while left:
        chunk = stream.read(left)
        if not chunk:
            return None
        chunks.append(chunk)
        left -= len(chunk)
    return b"".join(chunks)


def iter_clips(video, duration=None):
    """16 RGB frames over 2 s, 1 s hop; zero-based reference video time."""
    cmd = [ffmpeg(), "-v", "error", "-threads", "2", "-i", str(video)]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-an", "-vf", "fps=8,scale=224:126,pad=224:224:0:49:black",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frames = []
    count = 0
    try:
        while (raw := read_exact(process.stdout, 224 * 224 * 3)) is not None:
            frames.append(np.frombuffer(raw, np.uint8).reshape(224, 224, 3))
            count += 1
            if len(frames) == 16:
                yield (count - 8) / 8, np.stack(frames)
                frames = frames[8:]
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.terminate()
        code = process.wait()
        if code not in (0, 255) and count == 0:
            raise RuntimeError(f"Video decode failed: ffmpeg exit {code}")


def field_weights(clips):
    """Green-pitch convex hull, dilated to include players, on the token grid."""
    result, coverages = [], []
    for clip in clips:
        masks = []
        for rgb in clip:
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            green = cv2.inRange(hsv, (25, 35, 25), (95, 255, 255))
            contours, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            mask = np.zeros((224, 224), np.uint8)
            if contours:
                contour = max(contours, key=cv2.contourArea)
                if cv2.contourArea(contour) > 1500:
                    cv2.fillConvexPoly(mask, cv2.convexHull(contour), 255)
                    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
            # Exclude padding. Fall back to the full real image if no pitch is found.
            mask[:49] = 0
            mask[175:] = 0
            if not mask.any():
                mask[49:175] = 255
            masks.append(cv2.resize(mask.astype(np.float32) / 255, (14, 14),
                                    interpolation=cv2.INTER_AREA))
        weights = np.stack(masks).reshape(8, 2, 14, 14).mean(axis=1)
        result.append(weights.reshape(-1))
        coverages.append(float(weights.mean()))
    return np.stack(result), coverages


def extract(duration=None, batch_size=4, device="auto"):
    import torch
    from transformers import ASTFeatureExtractor, ASTForAudioClassification, VideoMAEModel

    torch.manual_seed(0)
    torch.set_num_threads(4)
    selected = "cuda" if device == "auto" and torch.cuda.is_available() else device
    if selected == "auto":
        selected = "cpu"
    BASE.mkdir(parents=True, exist_ok=True)
    models = BASE / "models"
    manifest = json.loads((models / "manifest.json").read_text(encoding="utf-8"))
    model_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    video_model = VideoMAEModel.from_pretrained(models / "video", local_files_only=True,
                                               attn_implementation="sdpa").eval().to(selected)
    audio_model = ASTForAudioClassification.from_pretrained(
        models / "audio", local_files_only=True, attn_implementation="sdpa").eval().to(selected)
    audio_extractor = ASTFeatureExtractor.from_pretrained(models / "audio", local_files_only=True)
    whistle = [int(i) for i, name in audio_model.config.id2label.items() if name.lower() == "whistle"]
    if len(whistle) != 1:
        raise ValueError("The AudioSet model must expose exactly one Whistle class")
    video = ROOT / "raw" / "tactical" / "BAR-ATH_tactical.mp4"
    wav = BASE / ("audio_smoke.wav" if duration else "audio.wav")
    cmd = [ffmpeg(), "-v", "error", "-y", "-i", str(video)]
    if duration:
        cmd += ["-t", str(duration)]
    subprocess.run(cmd + ["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)],
                   check=True)
    from scipy.io import wavfile
    sr, raw = wavfile.read(wav)
    audio = raw.astype(np.float32) / 32768
    if sr != 16000:
        raise ValueError("Unexpected audio sample rate")
    output = BASE / ("features_smoke.npz" if duration else "features.npz")
    times, global_vectors, field_vectors, audio_vectors = [], [], [], []
    scores, covers = [], []
    batch, stamps = [], []
    started = time.perf_counter()

    def process_batch():
        clips = np.stack(batch)
        # Same normalization as the public VideoMAE processor; preserve full field FOV.
        pixels = torch.from_numpy(clips.copy()).permute(0, 1, 4, 2, 3).float() / 255
        pixels = ((pixels - 0.5) / 0.5).to(selected)
        masks, coverage = field_weights(clips)
        waves = []
        for stamp in stamps:
            a = round((stamp - 1) * sr)
            wave = audio[a:a + 2 * sr]
            waves.append(np.pad(wave, (0, max(0, 2 * sr - len(wave)))))
        audio_input = audio_extractor(waves, sampling_rate=sr, return_tensors="pt")
        audio_input = {k: v.to(selected) for k, v in audio_input.items()}
        amp = torch.autocast("cuda", dtype=torch.float16) if selected == "cuda" else contextlib.nullcontext()
        with torch.inference_mode(), amp:
            tokens = video_model(pixel_values=pixels).last_hidden_state
            weights = torch.as_tensor(masks, device=selected, dtype=tokens.dtype).unsqueeze(-1)
            pooled = (tokens * weights).sum(1) / weights.sum(1).clamp_min(1)
            audio_out = audio_model(**audio_input, output_hidden_states=True)
            embedding = audio_out.hidden_states[-1][:, :2].mean(1)
            probability = audio_out.logits.float().sigmoid()[:, whistle[0]]
        global_vectors.extend(tokens.mean(1).float().cpu().numpy())
        field_vectors.extend(pooled.float().cpu().numpy())
        audio_vectors.extend(embedding.float().cpu().numpy())
        scores.extend(probability.cpu().numpy().tolist())
        times.extend(stamps)
        covers.extend(coverage)
        print(f"clips={len(times)} video_time={times[-1]:.0f}s elapsed={time.perf_counter()-started:.1f}s", flush=True)
        batch.clear()
        stamps.clear()

    for stamp, clip in iter_clips(video, duration):
        batch.append(clip)
        stamps.append(stamp)
        if len(batch) == batch_size:
            process_batch()
    if batch:
        process_batch()
    elapsed = time.perf_counter() - started
    np.savez_compressed(output, times=np.asarray(times), video=np.asarray(global_vectors, np.float32),
                        field=np.asarray(field_vectors, np.float32), audio=np.asarray(audio_vectors, np.float32),
                        whistle=np.asarray(scores, np.float32), field_coverage=np.asarray(covers, np.float32))
    meta = {"device": selected, "clips": len(times), "elapsed_seconds": elapsed,
            "clip_seconds": 2, "hop_seconds": 1, "frames_per_clip": 16,
            "complete": duration is None, "model_manifest_sha256": model_hash,
            "video": str(video), "video_bytes": video.stat().st_size,
            "audio_samples": len(audio), "max_whistle_score": float(max(scores)),
            "torch": torch.__version__, "parameters": "frozen; no GT used"}
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "extract"))
    parser.add_argument("--duration", type=float, help="Smoke test only; cannot score full-match fusion")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()
    if args.action == "audit":
        audit()
    else:
        extract(args.duration, args.batch_size, args.device)


if __name__ == "__main__":
    main()
