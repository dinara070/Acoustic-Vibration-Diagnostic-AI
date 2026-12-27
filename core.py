"""Сигнали та аналіз."""
import io

import numpy as np
import streamlit as st
from scipy import signal
from scipy.io import wavfile

FMAX = 6000
BANDS = [(0, 300), (300, 1000), (1000, 2500), (2500, 6000)]


# ---------- сигнали ----------
def demo(case, seed, sr=16000):
    rng = np.random.default_rng(seed)
    t = np.arange(2 * sr) / sr
    f0 = [420, 428, 438][case] + rng.uniform(-0.5, 0.5)
    x = 0.35 * np.sin(2 * np.pi * f0 * t) + 0.15 * np.sin(4 * np.pi * f0 * t)
    x += [0.10, 0.13, 0.18][case] * rng.standard_normal(len(t))
    if case == 2:
        x += 0.2 * np.sin(2 * np.pi * 1850 * t)
        x[::sr // 37] += 0.8
    return x, sr


def read_wav(file):
    try:
        sr, x = wavfile.read(io.BytesIO(file.getvalue()))
    except ValueError:
        st.error(f"Не вдалося прочитати {file.name}. Потрібен WAV.")
        st.stop()
    scale = np.iinfo(x.dtype).max if np.issubdtype(x.dtype, np.integer) else 1
    offset = 128 if x.dtype == np.uint8 else 0
    x = (x.astype(float) - offset) / scale
    if x.ndim > 1:
        x = x.mean(axis=1)
    if len(x) < sr:
        st.error("Кожен запис має тривати щонайменше 1 секунду.")
        st.stop()
    return x - x.mean(), sr


# ---------- аналіз ----------
def spectrum(x, sr):
    """Усереднений спектр Велча з кроком близько 4 Гц (до 6000 Гц)."""
    f, p = signal.welch(x, sr, nperseg=sr // 4)
    keep = f <= FMAX
    return f[keep], p[keep]


def measure(p, others):
    """Косинусна відстань і середнє 5 найбільших Z-score відносно еталонів."""
    db = 10 * np.log10(np.array(others) + 1e-12)
    z = (10 * np.log10(p + 1e-12) - db.mean(0)) / np.maximum(db.std(0), 2.0)
    a, b = np.sqrt(p), np.sqrt(np.array(others)).mean(0)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return cos, float(np.sort(np.abs(z))[-5:].mean())


def analyze(x, sr, refs):
    f, p = spectrum(x, sr)
    ref = [spectrum(r, sr)[1] for r, _ in refs]
    # Поріг: наскільки кожен справний запис відрізняється від решти справних
    loo = [measure(q, ref[:i] + ref[i + 1:]) for i, q in enumerate(ref)]
    limit_cos = max(1.3 * max(1 - c for c, _ in loo), 0.03)
    limit_z = max(1.3 * max(z for _, z in loo), 3.0)
    cos, z = measure(p, ref)
    ratio = max((1 - cos) / limit_cos, z / limit_z)

    amp = np.sqrt(p) / (np.linalg.norm(np.sqrt(p)) + 1e-12)
    ref_amp = np.sqrt(ref).mean(0)
    ref_amp /= np.linalg.norm(ref_amp) + 1e-12
    diffs = [float(np.abs(amp - ref_amp)[(f >= lo) & (f <= hi)].mean())
             for lo, hi in BANDS]
    peaks, _ = signal.find_peaks(amp, distance=3)
    peaks = peaks[np.argsort(amp[peaks])[::-1]][:5]
    rms = lambda s: np.sqrt(np.mean(s ** 2))
    return dict(
        f=f, amp=amp, ref_amp=ref_amp, cos=cos, z=z, ratio=ratio, diffs=diffs,
        health=100 / (1 + 0.25 * ratio ** 4),
        rms=rms(x) / (np.mean([rms(r) for r, _ in refs]) + 1e-12),
        centroid=float((f * np.sqrt(p)).sum() / (np.sqrt(p).sum() + 1e-12)),
        peaks=[(f[i], amp[i]) for i in peaks],
    )


