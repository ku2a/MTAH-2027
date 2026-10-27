"""Narrow-band whistle features of the tactical audio (out/audio/whistle_feats.npz).

The referee whistle in this match is a steady tone at ~3.85-3.95 kHz (found at both kickoffs,
1.6-0.8 s before the ball is played). Per 20 ms hop:
  contrast  = peak dB inside the whistle band minus median dB of the flanking bands
  harm      = same for the 2nd harmonic band (crowd noise has no harmonic structure)
  peak_hz   = frequency of the peak inside the whistle band
"""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AUDIO = os.path.join(ROOT, "out", "audio")
SR, NFFT, HOP = 22050, 2048, 441
WHISTLE = (3600, 4300)
FLANK = [(2800, 3400), (4500, 5200)]
HARM = (7200, 8600)
HARM_FLANK = [(6400, 7000), (8800, 9600)]

audio = np.load(os.path.join(AUDIO, "tactical_22k.npy")).astype(np.float32) / 32768
freqs = np.fft.rfftfreq(NFFT, 1 / SR)
def mask(lo, hi):
    return (freqs >= lo) & (freqs <= hi)
mw, mh = mask(*WHISTLE), mask(*HARM)
mf = mask(*FLANK[0]) | mask(*FLANK[1])
mhf = mask(*HARM_FLANK[0]) | mask(*HARM_FLANK[1])
window = np.hanning(NFFT).astype(np.float32)
n_hops = (len(audio) - NFFT) // HOP + 1
contrast = np.empty(n_hops, np.float32); harm = np.empty(n_hops, np.float32)
peak_hz = np.empty(n_hops, np.float32); level = np.empty(n_hops, np.float32)
CH = 10000
for s in range(0, n_hops, CH):
    e = min(n_hops, s + CH)
    idx = (np.arange(s, e) * HOP)[:, None] + np.arange(NFFT)[None]
    db = 10 * np.log10(np.abs(np.fft.rfft(audio[idx] * window, axis=1)) ** 2 + 1e-12)
    w = db[:, mw]
    contrast[s:e] = w.max(1) - np.median(db[:, mf], 1)
    harm[s:e] = db[:, mh].max(1) - np.median(db[:, mhf], 1)
    peak_hz[s:e] = freqs[mw][w.argmax(1)]
    level[s:e] = w.max(1)
np.savez(os.path.join(AUDIO, "whistle_feats.npz"), contrast=contrast, harm=harm,
         peak_hz=peak_hz, level=level, hop_s=HOP / SR)
print("hops", n_hops, "contrast pct", np.percentile(contrast, [50, 90, 99, 99.9]).round(1),
      "harm pct", np.percentile(harm, [50, 90, 99, 99.9]).round(1))
