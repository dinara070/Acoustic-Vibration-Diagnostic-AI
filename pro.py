"""Розширені інструменти сторінок."""
import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import signal, stats

from core import analyze, demo, read_wav
from extras import COLS, history

LEVELS = ["Норма", "Увага", "Критично"]
COLORS = ["#4ade80", "#fbbf24", "#f87171"]


def overview(table, show):
    s = st.session_state
    st.subheader("Аналітика парку")
    last = history().groupby("Механізм").tail(1)
    t1, t2, t3 = st.tabs(["Стан", "Теплова карта", "Ризик простою"])
    with t1:
        a, b = st.columns(2)
        with a:
            show(go.Figure(go.Indicator(
                mode="gauge+number", value=float(last["Індекс"].mean()) if len(last) else 0,
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#38bdf8"}})),
                "Індекс парку", "", "")
        with b:
            show(go.Figure(go.Pie(labels=LEVELS, hole=0.6, sort=False,
                                  values=[int((last["Статус"] == v).sum()) for v in LEVELS],
                                  marker={"colors": COLORS})), "Статуси", "", "")
    with t2:
        frame = history()
        frame["День"] = frame["Час"].dt.strftime("%m-%d")
        grid = frame.pivot_table(index="Механізм", columns="День", values="Індекс",
                                 aggfunc="min")
        show(go.Figure(go.Heatmap(z=grid.values, x=list(grid.columns), y=list(grid.index),
                                  zmin=0, zmax=100, colorscale="RdYlGn")),
             "Найгірший індекс за день", "День", "")
    with t3:
        a, b = st.columns(2)
        cost = a.number_input("Вартість години простою, грн", 0, value=2000, step=500)
        hours = b.number_input("Годин на аварійний ремонт", 0, value=8)
        bad = int((last["Статус"] == "Критично").sum())
        st.metric("Під ризиком", f"{bad * cost * hours:,.0f} грн".replace(",", " "))
        st.caption("Сценарна оцінка: критичні вузли × години × вартість. Не прогноз.")


def passports(table):
    s = st.session_state
    st.subheader("Паспорти та графік перевірок")
    t1, t2 = st.tabs(["Паспорт", "Графік"])
    with t1:
        name = st.selectbox("Механізм", list(s.assets), key="pass_asset")
        a = s.assets[name]
        c1, c2, c3 = st.columns(3)
        rpm = c1.number_input("Оберти, об/хв (0 — невідомо)", 0, 100000,
                              a.get("rpm", 0), key=f"rpm_{name}")
        every = c2.number_input("Перевіряти кожні, днів", 1, 365,
                                a.get("interval", 7), key=f"int_{name}")
        crit = c3.selectbox("Критичність", ["Низька", "Середня", "Висока"],
                            ["Низька", "Середня", "Висока"].index(a.get("crit", "Середня")),
                            key=f"crit_{name}")
        a.update(rpm=rpm, interval=every, crit=crit)
        if rpm:
            st.info(f"Частота обертання: {rpm / 60:.1f} Гц")
    with t2:
        last = history().groupby("Механізм")["Час"].max()
        rows = []
        for n, a in s.assets.items():
            due = last[n] + timedelta(days=a.get("interval", 7)) if n in last else datetime.now()
            left = (due.date() - datetime.now().date()).days
            rows.append({"Механізм": n, "Критичність": a.get("crit", "Середня"),
                         "Наступна перевірка": f"{due:%d.%m.%Y}",
                         "Стан графіка": "Прострочено" if left < 0 else
                         "Сьогодні" if left == 0 else f"Через {left} дн."})
        table(rows)


def lab(name, asset, r, x, sr, table, show):
    st.subheader("Лабораторія сигналу")
    t1, t2, t3 = st.tabs(["Метрики та ритм", "Гармоніки", "Порівняння A/B"])
    with t1:
        rms = float(np.sqrt(np.mean(x ** 2))) + 1e-12
        cols = st.columns(4)
        for col, (label, value) in zip(cols, [
            ("RMS", f"{rms:.3f}"), ("Пік", f"{np.abs(x).max():.3f}"),
            ("Крест-фактор", f"{np.abs(x).max() / rms:.2f}"),
            ("Ексцес", f"{stats.kurtosis(x, fisher=False):.2f}")]):
            col.metric(label, value, border=True)
        env = np.abs(signal.hilbert(x))
        spec = np.abs(np.fft.rfft((env - env.mean()) * np.hanning(len(env))))
        f = np.fft.rfftfreq(len(env), 1 / sr)
        keep = (f >= 0.5) & (f <= 200)
        f, spec = f[keep], spec[keep]
        show(go.Figure(go.Scatter(x=f, y=spec)), "Спектр обвідної", "Гц", "Сила")
        peak = f[np.argmax(spec)]
        if spec.max() > 6 * np.median(spec):
            st.info(f"Виражений ритм: {peak:.1f} Гц, тобто {peak * 3600:,.0f} подій за годину.")
        else:
            st.info("Вираженого ритму ударів не виявлено.")
    with t2:
        rpm = asset.get("rpm", 0)
        if not rpm:
            st.info("Вкажіть оберти в паспорті на сторінці «Механізми».")
        else:
            rows = []
            for k in range(1, 6):
                near = np.abs(r["f"] - k * rpm / 60) <= 4
                if near.any():
                    rows.append({"Гармоніка": f"{k}×", "Гц": round(k * rpm / 60, 1),
                                 "Амплітуда": round(float(r["amp"][near].max()), 4),
                                 "До фону": f"{r['amp'][near].max() / np.median(r['amp']):.1f}×"})
            table(rows)
    with t3:
        file = st.file_uploader("Другий запис (WAV)", type="wav", key="ab_file")
        other = read_wav(file) if file else None
        if other is None and asset["demo"]:
            kind = st.selectbox("Або демо-сценарій", ["Справний", "Знос", "Критичний"])
            other = demo(["Справний", "Знос", "Критичний"].index(kind), 900)
        if other and other[1] == sr:
            r2 = analyze(other[0], sr, asset["refs"])
            fig = go.Figure()
            fig.add_scatter(x=r["f"], y=r["amp"], name="A (поточний)")
            fig.add_scatter(x=r2["f"], y=r2["amp"], name="B")
            show(fig, "A проти B", "Гц", "Норм. амплітуда")
            table([{"Запис": n, "Індекс": round(float(v["health"]), 1),
                    "Z-score": round(v["z"], 1), "Косинус": round(v["cos"], 4)}
                   for n, v in (("A", r), ("B", r2))])
        elif other:
            st.error("Частоти дискретизації записів різні.")


def work_orders(table):
    s = st.session_state
    st.subheader("Наряди та статистика")
    t1, t2, t3 = st.tabs(["Створити тривогу", "Наряд на роботу", "Статистика"])
    with t1:
        with st.form("manual", clear_on_submit=True):
            name = st.selectbox("Механізм", list(s.assets))
            lvl = st.selectbox("Рівень", LEVELS[1:])
            note = st.text_input("Що помітили")
            if st.form_submit_button("Створити"):
                s.alerts.append(dict(id=max((a["id"] for a in s.alerts), default=0) + 1,
                                     asset=name, level=lvl, note=note, state="Нова",
                                     time=datetime.now()))
                st.rerun()
    with t2:
        opened = {f"#{a['id']} {a['asset']}": a for a in s.alerts if a["state"] != "Закрита"}
        if opened:
            a = opened[st.selectbox("Тривога", list(opened))]
            text = (f"НАРЯД №{a['id']}\nМеханізм: {a['asset']}\nРівень: {a['level']}\n"
                    f"Виявлено: {a['time']:%d.%m.%Y %H:%M}\n"
                    f"Відповідальний: {a.get('who') or '________'}\n"
                    f"Коментар: {a.get('note') or '—'}\n\nПідпис: ________\n")
            st.code(text, language=None)
            st.download_button("Завантажити наряд", text.encode("utf-8-sig"),
                               f"order_{a['id']}.txt")
        else:
            st.info("Відкритих тривог немає.")
    with t3:
        table([{"Механізм": n,
                "Усього тривог": sum(a["asset"] == n for a in s.alerts),
                "Відкритих": sum(a["asset"] == n and a["state"] != "Закрита" for a in s.alerts)}
               for n in s.assets])


def forecast(table, show):
    st.subheader("Прогноз і статистика")
    frame = history()
    t1, t2 = st.tabs(["Прогноз", "Статистика"])
    with t1:
        name = st.selectbox("Механізм", list(st.session_state.assets), key="fc_asset")
        part = frame[frame["Механізм"] == name].tail(5)
        days = (part["Час"] - part["Час"].min()).dt.total_seconds() / 86400
        if len(part) < 3 or days.max() < 1:
            st.info("Потрібні щонайменше 3 заміри з проміжком від доби.")
        else:
            slope, base = np.polyfit(days, part["Індекс"].astype(float), 1)
            end = days.max()
            xs = np.linspace(0, end + 7, 40)
            fig = go.Figure()
            fig.add_scatter(x=days, y=part["Індекс"], mode="markers", name="Заміри")
            fig.add_scatter(x=xs, y=np.clip(slope * xs + base, 0, 100), name="Тренд",
                            line={"dash": "dash"})
            show(fig, "Лінійний тренд на 7 днів", "Дні", "Індекс")
            now = float(part["Індекс"].iloc[-1])
            if now < 80:
                st.error("Індекс уже нижче норми: огляньте механізм, не чекаючи прогнозу.")
            elif slope < -0.1:
                st.warning(f"За цим трендом межа 80% приблизно через "
                           f"{max(0, (slope * end + base - 80) / -slope):.0f} дн.")
            else:
                st.success("Спадного тренду не видно.")
            st.caption("Груба оцінка за кількома точками, не гарантія.")
    with t2:
        if len(frame):
            table([{"Механізм": n, "Замірів": len(g), "Мін.": g["Індекс"].min(),
                    "Середній": round(float(g["Індекс"].mean()), 1), "Макс.": g["Індекс"].max()}
                   for n, g in frame.groupby("Механізм")])


def backup():
    s = st.session_state
    st.subheader("Повна резервна копія")
    keys = ["place", "demo", "rpm", "interval", "crit"]
    data = {"assets": {n: {k: a[k] for k in keys if k in a} for n, a in s.assets.items()},
            "log": s.log, "alerts": s.alerts,
            "repairs": s.get("repairs", [])}
    st.download_button("Зберегти копію (JSON)",
                       json.dumps(data, ensure_ascii=False, default=lambda v: v.isoformat()
                                  if hasattr(v, "isoformat") else float(v)),
                       "acoustic_backup.json", "application/json")
    file = st.file_uploader("Відновити з копії", type="json")
    st.caption("Замінює журнал, тривоги та ремонти. Власні аудіоеталони в копію не входять.")
    if file and st.button("Відновити все"):
        try:
            data = json.load(file)
            assets = {}
            for n, a in data["assets"].items():
                refs = s.assets.get(n, {}).get("refs") or (
                    [demo(0, i) for i in range(1, 6)] if a["demo"] else [])
                assets[n] = {**a, "refs": refs}
            log = [{**{k: row[k] for k in COLS}, "Час": datetime.fromisoformat(row["Час"])}
                   for row in data["log"] if row["Механізм"] in assets]
            alerts = [{**a, "id": int(a["id"]), "time": datetime.fromisoformat(a["time"])}
                      for a in data["alerts"] if a["asset"] in assets]
            keys = ["Дата", "Механізм", "Робота", "Витрати, грн"]
            repairs = [{k: r[k] for k in keys} for r in data.get("repairs", [])
                       if r["Механізм"] in assets]
            if not assets:
                raise ValueError
        except (KeyError, ValueError, TypeError, AttributeError):
            st.error("Файл копії пошкоджений або не від цього застосунку.")
            return
        s.assets, s.log, s.alerts, s.repairs = assets, log, alerts, repairs
        st.rerun()
