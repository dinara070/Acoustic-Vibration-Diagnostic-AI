"""Інтерактивні інструменти для демонстрації."""
import io
from datetime import datetime
from urllib.parse import quote

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import signal

from core import FMAX
from wow import COLOR, latest


def open_from_qr():
    """Посилання ?asset=Назва відкриває діагностику цього механізму."""
    name = st.query_params.get("asset")
    if name in st.session_state.assets:
        st.session_state.page = "Діагностика"
        st.session_state.diag_asset = name
        del st.query_params["asset"]


def assistant():
    s, last = st.session_state, latest()
    st.subheader("Помічник за даними")
    st.caption("Відповідає за правилами з вашого журналу, без зовнішнього ШІ.")
    q = st.selectbox("Запитання", ["Що зараз найгірше?", "Що погіршилося?",
                                   "Які тривоги відкриті?", "Який план на сьогодні?"])
    bad = last[last["Статус"] != "Норма"].sort_values("Індекс")
    opened = [a for a in s.alerts if a["state"] != "Закрита"]
    if q == "Що зараз найгірше?":
        text = (f"{bad.index[0]}: індекс {bad['Індекс'].iloc[0]}%." if len(bad)
                else "Відхилень в останніх замірах немає.")
    elif q == "Що погіршилося?":
        worse = [n for n in last.index
                 if (v := [r["Індекс"] for r in s.log if r["Механізм"] == n])
                 and len(v) > 1 and v[-1] < v[-2] - 5]
        text = ", ".join(worse) or "Помітного погіршення між останніми замірами немає."
    elif q == "Які тривоги відкриті?":
        text = "; ".join(f"{a['asset']} ({a['level']})" for a in opened) or "Відкритих немає."
    else:
        text = ("Спершу оглянути: " + ", ".join(bad.index) + ". Потім повторити заміри."
                if len(bad) else "Планові заміри за графіком.")
    st.info(text)


def qr_labels():
    st.subheader("QR-наклейка на механізм")
    name = st.selectbox("Механізм", list(st.session_state.assets), key="qr_asset")
    base = st.text_input("Адреса застосунку",
                         "https://acoustic-vibration-diagnostic-ai.streamlit.app")
    link = f"{base.rstrip('/')}/?asset={quote(name)}"
    try:
        import qrcode
    except ImportError:
        st.warning("Оновіть requirements.txt і перезапустіть застосунок.")
        return
    png = io.BytesIO()
    qrcode.make(link).save(png, "PNG")
    a, b = st.columns([1, 3])
    a.image(png.getvalue(), width=220)
    b.write(f"Наклейте на «{name}»: сканування телефоном відкриє його діагностику.")
    b.download_button("Завантажити QR", png.getvalue(), "qr.png", "image/png")


def moving_spectrum(x, sr, show):
    st.subheader("Спектр у русі")
    f, t, S = signal.spectrogram(x, sr, nperseg=sr // 10)
    keep = f <= FMAX
    db = 10 * np.log10(S[keep] + 1e-12)
    step = max(1, len(t) // 40)

    def line(i):
        return go.Scatter(x=f[keep], y=db[:, i], line_color="#38bdf8")

    fig = go.Figure(line(0), frames=[go.Frame(data=[line(i)])
                                     for i in range(0, len(t), step)])
    fig.update_yaxes(range=[db.min(), db.max() + 5])
    fig.update_layout(updatemenus=[{"type": "buttons", "bgcolor": "#10283f",
        "font": {"color": "#38bdf8"}, "buttons": [{"label": "▶ Відтворити",
        "method": "animate", "args": [None, {"frame": {"duration": 80}}]}]}])
    show(fig, "Як змінюється звук у часі", "Гц", "дБ")


def troubleshooter(table):
    st.subheader("Майстер пошуку несправності")
    signs = {"Ритмічні удари": {"Підшипник": 3, "Зуб шестерні": 3, "Люфт кріплення": 1},
             "Шипіння або скрегіт": {"Сухе мастило": 3, "Бруд або тертя": 2, "Підшипник": 1},
             "Гул, що росте з обертами": {"Дисбаланс": 3, "Підшипник": 2},
             "Деренчання корпусу": {"Люфт кріплення": 3, "Дисбаланс": 1},
             "Перегрів": {"Сухе мастило": 2, "Бруд або тертя": 2}}
    seen = st.multiselect("Що ви помічаєте?", list(signs))
    scores = {}
    for sign in seen:
        for cause, weight in signs[sign].items():
            scores[cause] = scores.get(cause, 0) + weight
    if scores:
        top = max(scores.values())
        table([{"Ймовірний напрям перевірки": c, "Збіг ознак": "●" * round(5 * v / top)}
               for c, v in sorted(scores.items(), key=lambda i: -i[1])])
        st.caption("Орієнтир для огляду, а не діагноз.")


def anomaly_map(show):
    st.subheader("Карта аномалій")
    fig = go.Figure()
    for status, color in COLOR.items():
        rows = [r for r in st.session_state.log if r["Статус"] == status]
        fig.add_scatter(x=[r["Zscore"] for r in rows], y=[r["Косинус"] for r in rows],
                        text=[r["Механізм"] for r in rows], name=status, mode="markers",
                        marker={"color": color, "size": 14, "opacity": 0.8})
    show(fig, "Праворуч і нижче — гірше", "Z-score", "Косинусна подібність")


def handover():
    st.subheader("Передача зміни")
    who = st.text_input("Наступна зміна (ім’я)")
    note = st.text_area("Важливо знати")
    lines = [f"Передача зміни, {datetime.now():%d.%m.%Y %H:%M}", f"Кому: {who or '—'}"]
    lines += [f"• {n}: {r['Статус']}, {r['Індекс']}%" for n, r in latest().iterrows()]
    lines += [f"• Відкрита тривога: {a['asset']} ({a['state']})"
              for a in st.session_state.alerts if a["state"] != "Закрита"]
    text = "\n".join(lines + [f"Примітка: {note or '—'}"])
    st.code(text, language=None)
    st.download_button("Завантажити", text.encode("utf-8-sig"), "handover.txt")
