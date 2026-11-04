"""Per-hop spectral features of the tactical audio for whistle detection.

Hop = 20 ms (2 hops per video frame). For each hop, inside the 1.5-6 kHz band: the strongest bin
(dB and frequency) and its prominence over the band median ("tonality"). A referee whistle is a
loud, narrow, stable tone, so it shows up as high tonality with a steady peak frequency.
Output: out/audio/spec_feats.npz.
"""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AUDIO = os.path.join(ROOT, "out", "audio")
SR, NFFT, HOP = 22050, 1024, 441
BAND = (1500, 6000)

audio = np.load(os.path.join(AUDIO, "tactical_22k.npy")).astype(np.float32) / 32768
freqs = np.fft.rfftfreq(NFFT, 1 / SR)
band = (freqs >= BAND[0]) & (freqs <= BAND[1])
fband = freqs[band]
window = np.hanning(NFFT).astype(np.float32)
n_hops = (len(audio) - NFFT) // HOP + 1

peak_db = np.empty(n_hops, np.float32)
peak_hz = np.empty(n_hops, np.float32)
med_db = np.empty(n_hops, np.float32)
tot_db = np.empty(n_hops, np.float32)
CH = 20000
for s in range(0, n_hops, CH):
    e = min(n_hops, s + CH)
    idx = (np.arange(s, e) * HOP)[:, None] + np.arange(NFFT)[None]
    spec = np.abs(np.fft.rfft(audio[idx] * window, axis=1)) ** 2 + 1e-12
    b = 10 * np.log10(spec[:, band])
    k = b.argmax(1)
    peak_db[s:e] = b[np.arange(len(k)), k]
    peak_hz[s:e] = fband[k]
    med_db[s:e] = np.median(b, 1)
    tot_db[s:e] = 10 * np.log10(spec.sum(1))
np.savez(os.path.join(AUDIO, "spec_feats.npz"), peak_db=peak_db, peak_hz=peak_hz,
         med_db=med_db, tot_db=tot_db, hop_s=HOP / SR)
print("hops", n_hops, "tonality pct", np.percentile(peak_db - med_db, [50, 90, 99, 99.9]).round(1))
