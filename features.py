"""Якість запису, маршрут обходу та ефект ремонту."""
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from extras import history

WEIGHT = {"Низька": 1.0, "Середня": 1.5, "Висока": 2.0}


def quality(x, sr):
    """Попереджає, якщо запису не варто довіряти."""
    problems = []
    if np.mean(np.abs(x) > 0.98) > 0.001:
        problems.append("перевантаження (кліпінг): зменште чутливість мікрофона")
    if np.sqrt(np.mean(x ** 2)) < 0.01:
        problems.append("сигнал дуже тихий: притисніть мікрофон щільніше")
    if len(x) < 3 * sr:
        problems.append("запис коротший за 3 с: краще 5–10 с")
    step = sr // 2
    levels = [np.sqrt(np.mean(x[i:i + step] ** 2)) for i in range(0, len(x) - step + 1, step)]
    if len(levels) > 2 and max(levels) > 2.5 * np.median(levels):
        problems.append("гучність стрибає: можливий сторонній шум або удар по мікрофону")
    if problems:
        st.warning("Перезапишіть, якщо можливо: " + "; ".join(problems) + ".")
    else:
        st.success("Явних проблем із записом не виявлено.")


def route(table):
    """Порядок обходу: критичність, індекс і прострочення, згруповано за місцями."""
    st.subheader("Маршрут обходу")
    assets = st.session_state.assets
    last = history().groupby("Механізм").tail(1).set_index("Механізм")
    items = []
    for name, a in assets.items():
        crit = a.get("crit", "Середня")
        if name in last.index:
            index = float(last.loc[name, "Індекс"])
            age = (datetime.now() - last.loc[name, "Час"]).days
            late = max(0, age - a.get("interval", 7))
            score = (100 - index) * WEIGHT[crit] + 5 * late
            reason = f"індекс {index:.0f}%" + (f", прострочено на {late} дн." if late else "")
        else:
            score, reason = 100 * WEIGHT[crit], "ще немає замірів"
        items.append((score, a["place"] or "Без місця", name, crit, reason))
    # Спершу місце з найтерміновішим вузлом, далі всі вузли цього місця
    top = {}
    for score, place, *_ in items:
        top[place] = max(score, top.get(place, 0))
    items.sort(key=lambda i: (-top[i[1]], i[1], -i[0]))
    rows = [{"Крок": k, "Місце": place, "Механізм": name, "Критичність": crit, "Чому": reason}
            for k, (_, place, name, crit, reason) in enumerate(items, 1)]
    table(rows)
    text = "\n".join(f"[ ] {r['Крок']}. {r['Місце']}: {r['Механізм']} ({r['Чому']})" for r in rows)
    st.download_button("Завантажити маршрут", text.encode("utf-8-sig"), "route.txt")


def repair_effect(table):
    """Останній замір до ремонту проти першого після нього."""
    st.subheader("Ефект ремонту")
    frame = history()
    rows = []
    for r in st.session_state.get("repairs", []):
        when = pd.to_datetime(r["Дата"], format="%d.%m.%Y %H:%M:%S", errors="coerce")
        if pd.isna(when):
            continue
        part = frame[frame["Механізм"] == r["Механізм"]]
        before, after = part[part["Час"] < when], part[part["Час"] > when]
        old = float(before["Індекс"].iloc[-1]) if len(before) else None
        new = float(after["Індекс"].iloc[0]) if len(after) else None
        rows.append({"Механізм": r["Механізм"], "Робота": r["Робота"],
                     "До, %": "—" if old is None else old,
                     "Після, %": "Потрібен замір" if new is None else new,
                     "Зміна": "—" if old is None or new is None else f"{new - old:+.1f}"})
    table(rows)
