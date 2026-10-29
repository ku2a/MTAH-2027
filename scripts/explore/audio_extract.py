"""Decode the tactical video's audio track to mono 22.05 kHz int16 (out/audio/tactical_22k.npy).

Local only: the file stays in out/ (gitignored). Nothing about the audio is printed beyond shape
and duration.
"""
import os
import subprocess
import sys

import imageio_ffmpeg
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from mtah_2027 import atd  # noqa: E402

VIDEO = atd.video_path("tactical")  # honours MTAH_DATA_DIR
OUT_DIR = os.path.join(ROOT, "out", "audio")
SR = 22050

os.makedirs(OUT_DIR, exist_ok=True)
cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", VIDEO, "-vn", "-ac", "1",
       "-ar", str(SR), "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1"]
raw = subprocess.run(cmd, capture_output=True, check=True).stdout
audio = np.frombuffer(raw, dtype=np.int16)
np.save(os.path.join(OUT_DIR, "tactical_22k.npy"), audio)
print("samples %d  duration %.2f s  (video 199319 frames = %.2f s)" % (len(audio), len(audio) / SR, 199319 / 25))
