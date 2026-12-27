"""Преміум-функції: по одній виразній на кожну сторінку."""
from datetime import datetime
from html import escape

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import signal

from core import FMAX
from extras import history

COLOR = {"Норма": "#4ade80", "Увага": "#fbbf24", "Критично": "#f87171"}


def latest():
    return history().groupby("Механізм").tail(1).set_index("Механізм")


def live_floor():
    s, last = st.session_state, latest()
    st.subheader("Живий цех")
    tiles = ""
    for name, a in s.assets.items():
        status = last.loc[name, "Статус"] if name in last.index else "Немає замірів"
        value = f"{last.loc[name, 'Індекс']:.0f}%" if name in last.index else "—"
        c = COLOR.get(status, "#64748b")
        tiles += (f'<div class="tile" style="--c:{c}"><span class="dot"></span> '
                  f'{escape(a["place"] or "Без місця")}<div class="val" style="color:{c}">{value}'
                  f'</div><b>{escape(name)}</b><div class="muted">{status}</div></div>')
    st.markdown(f'<div class="floor">{tiles}</div>', unsafe_allow_html=True)
    bad = [n for n in last.index if last.loc[n, "Статус"] != "Норма"]
    st.info(f"Підсумок: під наглядом {len(s.assets)}, потребують уваги {len(bad)}. "
            + (f"Почніть з: {min(bad, key=lambda n: last.loc[n, 'Індекс'])}." if bad
               else "За останніми замірами все в нормі."))


def radar(show):
    s, last = st.session_state, latest()
    st.subheader("Радар стану механізму")
    name = st.selectbox("Механізм", list(s.assets), key="radar_asset")
    if name not in last.index:
        st.info("Ще немає замірів.")
        return
    part = history().query("`Механізм` == @name")
    row = last.loc[name]
    opened = sum(a["asset"] == name and a["state"] != "Закрита" for a in s.alerts)
    values = [float(row["Індекс"]), max(0, float(row["Косинус"])) * 100,
              float((part["Статус"] == "Норма").mean() * 100),
              max(0, 100 - 50 * opened), min(100, len(part) * 20)]
    axes = ["Індекс", "Схожість", "Стабільність", "Без тривог", "Повнота даних"]
    fig = go.Figure(go.Scatterpolar(r=values + values[:1], theta=axes + axes[:1],
                                    fill="toself", line_color="#38bdf8"))
    fig.update_layout(polar={"bgcolor": "#0b0f19", "radialaxis": {"range": [0, 100]}})
    show(fig, name, "", "")


def sound_3d(name, r, x, sr, show):
    st.subheader("3D-ландшафт звуку")
    f, t, S = signal.spectrogram(x, sr, nperseg=sr // 20)
    keep = f <= FMAX
    z = 10 * np.log10(S[keep][:, ::max(1, len(t) // 80)] + 1e-12)
    fig = go.Figure(go.Surface(x=t[::max(1, len(t) // 80)], y=f[keep], z=z,
                               colorscale="Turbo", showscale=False))
    fig.update_layout(scene={"xaxis_title": "Час, с", "yaxis_title": "Гц",
                             "zaxis_title": "дБ"})
    show(fig, "Обертайте мишею", "", "")
    color = "#15803d" if r["ratio"] <= 1 else "#b45309" if r["ratio"] <= 1.6 else "#b91c1c"
    cert = (f'<meta charset="utf-8"><body style="font:18px sans-serif;max-width:640px;'
            f'margin:40px auto;border:6px double {color};padding:32px">'
            f'<h1>Акустичний паспорт (демо)</h1><h2>{escape(name)}</h2>'
            f'<p style="font-size:64px;color:{color}">{r["health"]:.0f}%</p>'
            f'<p>Косинусна подібність: {r["cos"]:.3f}<br>Z-score: {r["z"]:.1f}<br>'
            f'Дата: {datetime.now():%d.%m.%Y %H:%M}</p>'
            f'<small>Автоматична оцінка прототипу, не офіційний сертифікат.</small></body>')
    st.download_button("Завантажити акустичний паспорт", cert, "passport.html", "text/html")


def kanban():
    st.subheader("Канбан-дошка робіт")
    moves = {"Нова": "В роботі", "В роботі": "Закрита", "Закрита": "Нова"}
    for col, state in zip(st.columns(3), moves):
        items = [a for a in st.session_state.alerts if a["state"] == state]
        col.markdown(f"**{state} ({len(items)})**")
        for a in items:
            with col.container(border=True):
                hours = (datetime.now() - a["time"]).total_seconds() / 3600
                limit = 4 if a["level"] == "Критично" else 24
                st.write(f"#{a['id']} {a['asset']}")
                if state != "Закрита":
                    st.caption(f"{a['level']}. " + (f"SLA: лишилось {limit - hours:.0f} год"
                               if hours < limit else "SLA прострочено"))
                # Закрити можна лише через чекліст угорі сторінки
                if state != "В роботі":
                    st.button(f"→ {moves[state]}", key=f"kb{a['id']}", on_click=a.update,
                              kwargs={"state": moves[state]})


def simulator(show):
    st.subheader("Симулятор «що, якщо»")
    last = latest()
    if last.empty:
        st.info("Ще немає замірів.")
        return
    name = st.selectbox("Механізм", list(last.index), key="sim_name")
    a, b = st.columns(2)
    wear = a.slider("Припущений знос, пунктів за день", 0.0, 5.0, 1.0, 0.1)
    noise = b.slider("Невизначеність", 0.0, 5.0, 1.5, 0.1)
    start = float(last.loc[name, "Індекс"])
    steps = np.random.default_rng(1).normal(-wear, noise, (1000, 30))
    paths = np.clip(start + steps.cumsum(axis=1), 0, 100)
    days = np.arange(1, 31)
    low, mid, high = np.percentile(paths, [10, 50, 90], axis=0)
    fig = go.Figure()
    fig.add_scatter(x=days, y=high, line={"width": 0}, showlegend=False)
    fig.add_scatter(x=days, y=low, fill="tonexty", line={"width": 0}, name="80% сценаріїв")
    fig.add_scatter(x=days, y=mid, name="Медіана", line_color="#fbbf24")
    show(fig, "1000 сценаріїв на 30 днів", "День", "Індекс")
    st.metric("Частка сценаріїв, де індекс падає нижче 50%",
              f"{(paths.min(axis=1) < 50).mean():.0%}")
    st.caption("Ілюстрація за вашими припущеннями, а не прогноз залишкового ресурсу.")


def executive_report():
    st.subheader("Звіт для керівника")
    last = latest()
    author = st.text_input("Підготував")
    cards = "".join(
        f'<div style="border-left:8px solid {COLOR.get(r["Статус"], "#888")};padding:8px 16px;'
        f'margin:8px 0;background:#f4f6fa"><b>{escape(n)}</b>: {r["Індекс"]:.0f}%, '
        f'{escape(str(r["Статус"]))}</div>' for n, r in last.iterrows())
    opened = sum(a["state"] != "Закрита" for a in st.session_state.alerts)
    html = (f'<meta charset="utf-8"><body style="font:16px sans-serif;max-width:720px;'
            f'margin:40px auto"><h1>Акустичний Щит: стан обладнання</h1>'
            f'<p>{datetime.now():%d.%m.%Y}. Демонстраційні дані. Відкритих тривог: {opened}.</p>'
            f'{cards}<p>Підготував: {escape(author) or "________"}</p></body>')
    st.download_button("Завантажити звіт для керівника", html, "executive.html",
                       "text/html", type="primary")
