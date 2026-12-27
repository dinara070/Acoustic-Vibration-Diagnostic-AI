"""Acoustic & Vibration Diagnostic AI: streamlit run app.py"""
import io

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import signal
from scipy.io import wavfile

FMAX = 6000
BANDS = [(0, 300), (300, 1000), (1000, 2500), (2500, 6000)]
CASES = ["Еталон (справний вузол)", "Помірний знос / сухе мастило",
         "Критичний мікродефект (demo)"]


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


# ---------- інтерфейс ----------
st.set_page_config(page_title="Acoustic Diagnostic AI", page_icon="🩺", layout="wide")
st.title("Acoustic & Vibration Diagnostic AI")
st.caption("FFT, спектрограма, косинусна подібність та Z-score аномалій")

source = st.sidebar.radio("Джерело звуку", ["Демо", "Мікрофон", "WAV-файли"])
refs, test = [], None

if source == "Демо":
    case = CASES.index(st.radio("Сценарій", CASES, index=2, horizontal=True))
    refs = [demo(0, s) for s in range(1, 6)]
    test = demo(case, 100)
elif source == "WAV-файли":
    files = st.sidebar.file_uploader("Справні записи (мінімум 3)", type="wav",
                                     accept_multiple_files=True)
    refs = [read_wav(file) for file in files]
    file = st.sidebar.file_uploader("Запис для перевірки", type="wav")
    test = read_wav(file) if file else None
else:
    saved = st.session_state.setdefault("refs", [])
    rec = st.sidebar.audio_input("Справна робота", sample_rate=48000)
    if rec and st.sidebar.button("Додати до еталона"):
        saved.append(read_wav(rec))
    st.sidebar.write(f"Записів в еталоні: {len(saved)} (мінімум 3)")
    if st.sidebar.button("Очистити еталон"):
        saved.clear()
        st.rerun()
    refs = saved
    rec = st.sidebar.audio_input("Перевірка", sample_rate=48000)
    test = read_wav(rec) if rec else None

if len(refs) < 3 or test is None:
    st.info("Додайте щонайменше 3 справні записи та 1 запис для перевірки.")
    st.stop()
x, sr = test
if any(r_sr != sr for _, r_sr in refs):
    st.error("Усі записи повинні мати однакову частоту дискретизації.")
    st.stop()

r = analyze(x, sr, refs)
worst = "{}-{} Гц".format(*BANDS[int(np.argmax(r["diffs"]))])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Індекс здоров’я", f"{r['health']:.1f}%", border=True)
c2.metric("Косинусна подібність", f"{r['cos']:.4f}", border=True)
c3.metric("Аномалія (топ-5 Z-score)", f"{r['z']:.1f}σ", border=True)
c4.metric("RMS відносно еталона", f"{r['rms']:.2f}×", border=True)
if r["ratio"] <= 1:
    st.success("Норма: спектр відповідає еталону.")
elif r["ratio"] <= 1.6:
    st.warning(f"Увага: відхилення, найбільше у смузі {worst}.")
else:
    st.error(f"Дефект (аномалія спектра), найбільше у смузі {worst}.")
st.caption(f"Центроїд спектра: {r['centroid']:.1f} Гц")


def show(fig, title, xt, yt):
    fig.update_layout(title=title, xaxis_title=xt, yaxis_title=yt, height=330,
                      margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
    st.plotly_chart(fig)


left, right = st.columns([1.45, 1])
with left:
    fig = go.Figure()
    fig.add_scatter(x=r["f"], y=r["ref_amp"], name="Еталон", line_color="#38bdf8")
    fig.add_scatter(x=r["f"], y=r["amp"], name="Запис", line_color="#fb923c")
    show(fig, "Порівняння FFT-спектрів", "Частота, Гц", "Норм. амплітуда")
with right:
    st.subheader("Відхилення по смугах")
    top = max(max(r["diffs"]), 1e-9)
    for (lo, hi), d in zip(BANDS, r["diffs"]):
        st.progress(d / top, text=f"{lo}-{hi} Гц: {d:.5f}")

left, right = st.columns([1.45, 1])
with left:
    n = min(len(x), 2 * sr)
    step = max(1, n // 4000)
    fig = go.Figure(go.Scattergl(x=np.arange(0, n, step) / sr, y=x[:n:step],
                                 line_color="#38bdf8"))
    show(fig, "Сигнал у часі", "Час, с", "Амплітуда")
with right:
    f, t, S = signal.spectrogram(x, sr, nperseg=sr // 20)
    keep = f <= FMAX
    skip = max(1, len(t) // 400)
    fig = go.Figure(go.Heatmap(x=t[::skip], y=f[keep], colorscale="Turbo",
                               z=10 * np.log10(S[keep][:, ::skip] + 1e-12)))
    show(fig, "Спектрограма (до 6000 Гц)", "Час, с", "Частота, Гц")

st.subheader("Топ-5 домінантних піків спектра")
st.dataframe([{"#": i + 1, "Частота, Гц": round(float(fr), 1),
               "Норм. амплітуда": round(float(a), 4)}
              for i, (fr, a) in enumerate(r["peaks"])], hide_index=True)
