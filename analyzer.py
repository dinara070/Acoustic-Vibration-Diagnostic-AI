"""Математичне ядро: фільтр, спектральні ознаки, порівняння з еталоном."""
import io

import numpy as np
from scipy import signal, stats
from scipy.io import wavfile

N_BANDS = 48


def read_wav(data: bytes):
    """WAV -> (моно float у межах [-1, 1], частота дискретизації)."""
    sr, x = wavfile.read(io.BytesIO(data))
    if x.dtype == np.uint8:
        x = (x.astype(float) - 128) / 128
    elif np.issubdtype(x.dtype, np.integer):
        x = x.astype(float) / np.iinfo(x.dtype).max
    else:
        x = x.astype(float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x - x.mean(), sr


def bandpass(x, sr, low, high):
    high = min(high, 0.45 * sr)
    sos = signal.butter(4, [low, high], btype="bandpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x)


def features(x, sr, low, high):
    """Матриця ознак (кадри x ознаки) та центри смуг.

    Ознаки: форма спектра в 48 логарифмічних смугах (не залежить від
    гучності), ексцес (удари) і крест-фактор.
    """
    y = bandpass(x, sr, low, high)
    n = 2 ** int(np.log2(sr * 0.4))
    if len(y) < 3 * n:
        raise ValueError("Запис закороткий: потрібно щонайменше 2 секунди.")

    edges = np.geomspace(low, min(high, 0.45 * sr), N_BANDS + 1)
    centers = np.sqrt(edges[:-1] * edges[1:])
    freqs = np.fft.rfftfreq(n, 1 / sr)
    window = np.hanning(n)

    rows = []
    for start in range(0, len(y) - n + 1, n // 2):
        frame = y[start:start + n]
        power = np.abs(np.fft.rfft(frame * window)) ** 2
        bands = []
        for lo, hi, c in zip(edges[:-1], edges[1:], centers):
            mask = (freqs >= lo) & (freqs < hi)
            value = power[mask].mean() if mask.any() else np.interp(c, freqs, power)
            bands.append(10 * np.log10(value + 1e-12))
        bands = np.array(bands)
        rms = np.sqrt(np.mean(frame ** 2)) + 1e-12
        kurt = np.log(stats.kurtosis(frame, fisher=False) + 1e-12)
        crest = 20 * np.log10(np.max(np.abs(frame)) / rms + 1e-12)
        rows.append(np.concatenate([bands - bands.mean(), [kurt, crest]]))
    return np.array(rows), centers


def fit(reference, sr, low, high):
    """Модель «здорового» звуку зі списку еталонних записів."""
    F = np.vstack([features(x, sr, low, high)[0] for x in reference])
    mean = F.mean(axis=0)
    # Нижня межа розкиду, щоб дуже стабільний еталон не давав хибних тривог
    floor = np.concatenate([np.full(N_BANDS, 2.0), [0.25, 1.5]])
    std = np.maximum(F.std(axis=0), floor)
    dist = np.sqrt(np.mean(((F - mean) / std) ** 2, axis=1))
    threshold = max(1.2 * np.percentile(dist, 99), 1.0)
    return mean, std, threshold


def compare(x, sr, model, low, high):
    """Діагональна відстань Махаланобіса від еталона."""
    mean, std, threshold = model
    F, centers = features(x, sr, low, high)
    dist = np.sqrt(np.mean(((F - mean) / std) ** 2, axis=1))
    ratio = float(np.median(dist) / threshold)
    health = 100 / (1 + 0.25 * ratio ** 4)  # індекс, а не ймовірність

    current = F.mean(axis=0)
    a, b = current[:N_BANDS], mean[:N_BANDS]
    cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    excess = a - b
    bad = np.where((excess > 6) & (excess / std[:N_BANDS] > 2.5))[0]
    bad = bad[np.argsort(excess[bad])[::-1]][:3]
    return {
        "health": health,
        "ratio": ratio,
        "cosine": cosine,
        "anomalies": [(float(centers[i]), float(excess[i])) for i in bad],
        "impacts": float(np.exp(current[N_BANDS]) - np.exp(mean[N_BANDS])),
        "timeline": dist / threshold,
    }


def envelope_spectrum(x, sr, low, high):
    """Спектр обвідної: показує, як часто повторюються удари чи тікання."""
    env = np.abs(signal.hilbert(bandpass(x, sr, low, high)))
    env = signal.resample_poly(env, 1000, sr)
    env -= env.mean()
    n = max(len(env), 8192)
    spec = np.abs(np.fft.rfft(env * np.hanning(len(env)), n))
    freqs = np.fft.rfftfreq(n, 1 / 1000)
    mask = (freqs >= 0.5) & (freqs <= 200)
    return freqs[mask], spec[mask]


def demo_signal(kind, sr=16000, seconds=6, seed=0):
    """Синтетичний двигун: здоровий, з дефектом підшипника або сухий."""
    rng = np.random.default_rng(seed)
    t = np.arange(sr * seconds) / sr
    x = sum(a * np.sin(2 * np.pi * f * t) for f, a in [(120, .2), (240, .1), (480, .05)])
    x = x + 0.02 * rng.standard_normal(len(t))
    if kind == "Дефект підшипника":
        tail = np.arange(int(0.01 * sr)) / sr
        ring = np.exp(-tail * 600) * np.sin(2 * np.pi * 3500 * tail)
        hits = np.zeros(len(t))
        hits[::int(sr / 87)] = 1
        x += 0.35 * signal.fftconvolve(hits, ring)[:len(t)]
    elif kind == "Сухе мастило":
        x += 0.12 * bandpass(rng.standard_normal(len(t)), sr, 2000, 6000)
    return x, sr
