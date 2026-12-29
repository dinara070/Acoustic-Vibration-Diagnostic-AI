"""Професійні та навчальні інструменти."""
import random
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import signal

from core import demo

SOUNDS = ["Справний", "Знос", "Критичний дефект"]


def new_round():
    s = st.session_state
    s.quiz = (random.randrange(3), random.randrange(10000))
    s.quiz_answer = None


def answer(i):
    s = st.session_state
    s.quiz_answer = i
    s.score[0] += i == s.quiz[0]
    s.score[1] += 1


def sound_quiz():
    s = st.session_state
    st.subheader("Гра «Вгадай дефект за звуком»")
    s.setdefault("score", [0, 0])
    if "quiz" not in s:
        new_round()
    x, sr = demo(*s.quiz)
    st.audio(np.clip(x, -1, 1), sample_rate=sr)
    done = s.quiz_answer is not None
    for i, col in enumerate(st.columns(3)):
        col.button(SOUNDS[i], key=f"guess{i}", on_click=answer, args=(i,),
                   disabled=done, width="stretch")
    if done:
        if s.quiz_answer == s.quiz[0]:
            st.success("Правильно!")
        else:
            st.error(f"Ні, це був варіант «{SOUNDS[s.quiz[0]]}».")
        st.button("Наступний звук", on_click=new_round, type="primary")
    st.caption(f"Рахунок: {s.score[0]} з {s.score[1]}")


def import_assets():
    s = st.session_state
    st.subheader("Імпорт списку механізмів")
    st.download_button("Шаблон CSV", "name,place\nКомпресор,Цех 2\n".encode("utf-8-sig"),
                       "template.csv", "text/csv")
    file = st.file_uploader("CSV зі стовпцями name, place", type="csv", key="imp")
    if file and st.button("Імпортувати"):
        try:
            data = pd.read_csv(file, encoding="utf-8-sig").fillna("")
            rows = [(str(r["name"]).strip(), str(r["place"]).strip())
                    for r in data.to_dict("records")]
        except (KeyError, ValueError):
            st.error("Перевірте кодування UTF-8 та назви стовпців.")
            return
        added = 0
        for name, place in rows:
            if name and name not in s.assets:
                s.assets[name] = dict(place=place, refs=[], demo=False)
                added += 1
        st.toast(f"Додано механізмів: {added}")
        st.rerun()


def bearing(asset, x, sr, table, show):
    st.subheader("Калькулятор частот підшипника")
    a, b, c, d = st.columns(4)
    rpm = a.number_input("Оберти, об/хв", 60, 60000, asset.get("rpm") or 1500)
    n = b.number_input("Кількість кульок", 3, 40, 8)
    ball = c.number_input("Діаметр кульки, мм", 1.0, 100.0, 8.0)
    pitch = d.number_input("Діаметр по центрах кульок, мм", 5.0, 500.0, 34.0)
    if ball >= pitch:
        st.error("Діаметр кульки має бути меншим за діаметр по центрах.")
        return
    fr, k = rpm / 60, ball / pitch
    freqs = {"Зовнішнє кільце (BPFO)": n / 2 * fr * (1 - k),
             "Внутрішнє кільце (BPFI)": n / 2 * fr * (1 + k),
             "Кулька (BSF)": pitch / (2 * ball) * fr * (1 - k ** 2),
             "Сепаратор (FTF)": fr / 2 * (1 - k)}
    env = np.abs(signal.hilbert(x))
    spec = np.abs(np.fft.rfft((env - env.mean()) * np.hanning(len(env))))
    f = np.fft.rfftfreq(len(env), 1 / sr)
    floor = np.median(spec[(f > 1) & (f < 1000)]) + 1e-12
    rows = []
    for name, value in freqs.items():
        near = np.abs(f - value) <= max(1.0, value * 0.02)
        strength = float(spec[near].max() / floor) if near.any() else 0
        rows.append({"Елемент": name, "Частота, Гц": round(value, 1),
                     "Пік до фону": f"{strength:.1f}×",
                     "Оцінка": "Увага" if strength > 6 else "Норма"})
    table(rows)
    keep = (f > 1) & (f < 500)
    fig = go.Figure(go.Scatter(x=f[keep], y=spec[keep]))
    for value in freqs.values():
        if value < 500:
            fig.add_vline(x=value, line_dash="dot", line_color="#fbbf24")
    show(fig, "Обвідна та розрахункові частоти", "Гц", "Сила")
    st.caption("Геометрію візьміть із паспорта підшипника. Збіг піка ще не доводить дефект. "
               "«Норма» тут означає лише, що піка не видно.")


def five_why():
    st.subheader("Аналіз причини «5 чому»")
    alerts = {f"#{a['id']} {a['asset']}": a for a in st.session_state.alerts}
    if not alerts:
        st.info("Тривог ще немає.")
        return
    a = alerts[st.selectbox("Тривога", list(alerts), key="why_alert")]
    why = a.get("why", [""] * 5)
    a["why"] = [st.text_input(f"{i + 1}. Чому?", why[i], key=f"why{a['id']}_{i}")
                for i in range(5)]
    text = "\n".join([f"{a['asset']}: аналіз причини"]
                     + [f"{i + 1}. {w}" for i, w in enumerate(a["why"]) if w])
    st.download_button("Завантажити аналіз", text.encode("utf-8-sig"), "5why.txt")


def threshold(show):
    st.subheader("Власний поріг контролю")
    limit = st.slider("Тривожний індекс, %", 10, 95, 80)
    names = list(st.session_state.assets)
    counts = [sum(r["Механізм"] == n and r["Індекс"] < limit for r in st.session_state.log)
              for n in names]
    show(go.Figure(go.Bar(x=names, y=counts, marker_color="#f87171")),
         f"Замірів нижче {limit}%", "", "Кількість")


def repairs(table):
    s = st.session_state
    st.subheader("Журнал ремонтів і витрат")
    s.setdefault("repairs", [])
    with st.form("repair", clear_on_submit=True):
        name = st.selectbox("Механізм", list(s.assets))
        work = st.text_input("Що зроблено")
        cost = st.number_input("Витрати, грн", 0, step=100)
        if st.form_submit_button("Записати ремонт") and work.strip():
            s.repairs.append({"Дата": f"{datetime.now():%d.%m.%Y %H:%M:%S}", "Механізм": name,
                              "Робота": work.strip(), "Витрати, грн": int(cost)})
    table(s.repairs)
    if s.repairs:
        st.metric("Разом витрачено, грн", sum(r["Витрати, грн"] for r in s.repairs))
        st.download_button("Ремонти у CSV",
                           pd.DataFrame(s.repairs).to_csv(index=False).encode("utf-8-sig"),
                           "repairs.csv", "text/csv")
