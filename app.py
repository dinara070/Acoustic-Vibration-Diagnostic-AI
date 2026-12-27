"""Розумний стетоскоп: streamlit run app.py"""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import signal

import analyzer as an

st.set_page_config(page_title="Розумний стетоскоп", page_icon="🩺", layout="wide")
st.title("Розумний стетоскоп")
st.caption("Запишіть справний механізм як еталон, потім порівняйте з ним новий запис.")

with st.sidebar:
    st.header("Налаштування")
    source = st.radio("Джерело звуку", ["Демо", "Мікрофон", "WAV-файли"])
    low, high = st.slider("Смуга фільтра, Гц", 50, 20000, (80, 7000), step=10)
    st.info("Еталон і перевірку записуйте тим самим мікрофоном, "
            "у тій самій точці та на тих самих обертах.")

if high - low < 100:
    st.warning("Розширте смугу фільтра щонайменше до 100 Гц.")
    st.stop()

# Зміна джерела скидає еталон, щоб не змішувати різні тракти запису
if st.session_state.get("source") != source:
    st.session_state.source = source
    st.session_state.reference = []


def load(data):
    try:
        x, sr = an.read_wav(data)
    except ValueError:
        st.error("Не вдалося прочитати файл. Потрібен WAV.")
        return None
    if np.sqrt(np.mean(x ** 2)) < 1e-3:
        st.warning("Сигнал дуже тихий: притисніть мікрофон щільніше.")
    if np.mean(np.abs(x) > 0.99) > 0.001:
        st.warning("Сигнал перевантажений: зменште рівень запису.")
    return x, sr


left, right = st.columns(2)
test = None

with left:
    st.subheader("1. Еталон")
    if source == "Демо":
        if st.button("Завантажити здоровий двигун"):
            st.session_state.reference = [an.demo_signal("Здоровий", seed=s) for s in (1, 2, 3)]
    elif source == "Мікрофон":
        rec = st.audio_input("Запишіть 5–10 с справної роботи", sample_rate=48000, key="ref_mic")
        if rec and st.button("Додати запис до еталона"):
            item = load(rec.getvalue())
            if item:
                st.session_state.reference.append(item)
    else:
        files = st.file_uploader("Справні записи", type="wav", accept_multiple_files=True)
        st.session_state.reference = [i for f in files if (i := load(f.getvalue()))]
    st.write(f"Записів в еталоні: {len(st.session_state.reference)}")
    if source == "Мікрофон" and st.button("Очистити еталон"):
        st.session_state.reference = []
        st.rerun()

with right:
    st.subheader("2. Перевірка")
    if source == "Демо":
        kind = st.selectbox("Стан двигуна", ["Здоровий", "Дефект підшипника", "Сухе мастило"])
        test = an.demo_signal(kind, seed=10)
    elif source == "Мікрофон":
        rec = st.audio_input("Запишіть механізм для перевірки", sample_rate=48000, key="test_mic")
        if rec:
            test = load(rec.getvalue())
    else:
        f = st.file_uploader("Запис для перевірки", type="wav")
        if f:
            test = load(f.getvalue())

reference = st.session_state.reference
if not reference or test is None:
    st.info("Додайте еталон і запис для перевірки, щоб побачити результат.")
    st.stop()

x, sr = test
if any(r_sr != sr for _, r_sr in reference):
    st.error("Частоти дискретизації еталона й перевірки різні. Запишіть їх однаково.")
    st.stop()
if low >= 0.4 * sr:
    st.error("Нижня межа фільтра зависока для цього запису.")
    st.stop()

try:
    model = an.fit([r for r, _ in reference], sr, low, high)
    res = an.compare(x, sr, model, low, high)
except ValueError as e:
    st.error(str(e))
    st.stop()

st.divider()
a, b, c = st.columns(3)
a.metric("Індекс стану", f"{res['health']:.0f}%")
b.metric("Відхилення від порога", f"{res['ratio']:.2f}×")
c.metric("Косинусна подібність", f"{res['cosine']:.3f}")

if res["ratio"] <= 1:
    st.success("Звук відповідає еталону.")
elif res["ratio"] <= 1.5:
    st.warning("Є помітне відхилення. Повторіть замір і спостерігайте.")
else:
    st.error("Аномальний звук. Варто оглянути механізм.")

if res["ratio"] > 1:
    for freq, db in res["anomalies"]:
        st.write(f"Зайва енергія біля **{freq:.0f} Гц**: на {db:.0f} дБ вище еталона.")
    if res["impacts"] > 1:
        st.write("Побільшало ударних імпульсів: можливий дефект підшипника, "
                 "зуба шестерні або люфт.")
    elif any(f > 2000 for f, _ in res["anomalies"]):
        st.write("Виріс високочастотний шум: можливі тертя, бруд або сухе мастило.")

st.audio(x, sample_rate=sr)
y = an.bandpass(x, sr, low, high)
t1, t2, t3, t4 = st.tabs(["Спектр", "Спектрограма", "Осцилограма", "Ритм"])


def show(fig, xt, yt):
    fig.update_layout(xaxis_title=xt, yaxis_title=yt, height=400,
                      margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig)


with t1:
    fig = go.Figure()
    for name, sig in [("Еталон", reference[0][0]), ("Перевірка", x)]:
        f, p = signal.welch(an.bandpass(sig, sr, low, high), sr, nperseg=4096)
        m = (f >= low) & (f <= high)
        fig.add_scatter(x=f[m], y=10 * np.log10(p[m] + 1e-15), name=name)
    show(fig, "Частота, Гц", "Потужність, дБ")

with t2:
    f, t, S = signal.spectrogram(y, sr, nperseg=1024, noverlap=512)
    m = (f >= low) & (f <= high)
    step = max(1, len(t) // 600)
    fig = go.Figure(go.Heatmap(x=t[::step], y=f[m], z=10 * np.log10(S[m][:, ::step] + 1e-12),
                               colorscale="Magma"))
    show(fig, "Час, с", "Частота, Гц")

with t3:
    n = min(len(y), sr)  # перша секунда
    fig = go.Figure(go.Scattergl(x=np.arange(n) / sr, y=y[:n]))
    show(fig, "Час, с", "Амплітуда")

with t4:
    f, s = an.envelope_spectrum(x, sr, low, high)
    peak = f[np.argmax(s)]
    show(go.Figure(go.Scatter(x=f, y=s)), "Частота повторень, Гц", "Сила")
    st.write(f"Найсильніший ритм: **{peak:.2f} Гц** ({peak * 60:.0f} разів на хвилину).")
    st.caption("Для годинника 28 800 півколивань/год відповідають 8 Гц. "
               "Через нерівність «тік» і «так» головним може бути пік 4 Гц.")
