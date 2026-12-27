"""Додаткові функції сторінок."""
from datetime import datetime
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import signal

from core import BANDS, FMAX

COLS = ["Час", "Механізм", "Індекс", "Статус", "Zscore", "Косинус"]


def history():
    return pd.DataFrame(st.session_state.log, columns=COLS).sort_values("Час")


def check_asset(name):
    st.session_state.diag_asset = name
    st.session_state.page = "Діагностика"


def overview(table):
    """Черга перевірок: найгірші та давно не перевірені вузли."""
    s = st.session_state
    st.subheader("Що перевірити насамперед")
    last = history().groupby("Механізм").tail(1).set_index("Механізм")
    rows = []
    for name in s.assets:
        if name in last.index:
            row = last.loc[name]
            rows.append((row["Індекс"], name, row["Статус"],
                         (datetime.now() - row["Час"]).days))
        else:
            rows.append((-1, name, "Немає замірів", "—"))
    rows.sort(key=lambda r: r[0])
    table([{"Механізм": n, "Індекс": "—" if i < 0 else i, "Статус": st_,
            "Днів після заміру": d} for i, n, st_, d in rows])
    if rows:
        st.button(f"Перевірити: {rows[0][1]}", on_click=check_asset, args=(rows[0][1],))


def assets_tools():
    s = st.session_state
    st.subheader("Керування механізмом")
    name = st.selectbox("Оберіть механізм", list(s.assets), key="edit_asset")
    place = st.text_input("Нове місце", s.assets[name]["place"], key=f"place_{name}")
    sure = st.checkbox("Так, видалити разом з історією", key=f"sure_{name}")
    a, b, c = st.columns(3)
    if a.button("Зберегти місце"):
        s.assets[name]["place"] = place
        st.rerun()
    b.button("Перейти до діагностики", on_click=check_asset, args=(name,))
    if c.button("Видалити механізм", disabled=not sure or len(s.assets) == 1):
        del s.assets[name]
        s.log = [r for r in s.log if r["Механізм"] != name]
        s.alerts = [r for r in s.alerts if r["asset"] != name]
        st.rerun()


def diagnostic(r, x, sr, show):
    """Висновок, прослуховування, смуги, спектрограма та експорт."""
    worst = "{}–{} Гц".format(*BANDS[int(np.argmax(r["diffs"]))])
    st.subheader("Висновок")
    if r["ratio"] <= 1:
        st.success("Помітних відхилень немає. Повторіть замір за графіком.")
    else:
        st.warning(f"Найбільше відхилення у смузі {worst}. "
                   "Перевірте кріплення, підшипник і мастило. Це підказка, не діагноз.")
    st.audio(np.clip(x, -1, 1), sample_rate=sr)
    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Bar(x=[f"{a}–{b}" for a, b in BANDS], y=r["diffs"],
                               marker_color="#38bdf8"))
        show(fig, "Відхилення по смугах", "Гц", "Різниця")
    with right:
        f, t, S = signal.spectrogram(x, sr, nperseg=sr // 20)
        keep, skip = f <= FMAX, max(1, len(t) // 300)
        show(go.Figure(go.Heatmap(x=t[::skip], y=f[keep], colorscale="Turbo",
                                  z=10 * np.log10(S[keep][:, ::skip] + 1e-12))),
             "Спектрограма", "Час, с", "Гц")
    data = pd.DataFrame({"Гц": r["f"], "Еталон": r["ref_amp"], "Запис": r["amp"]})
    st.download_button("Завантажити спектр CSV", data.to_csv(index=False).encode("utf-8-sig"),
                       "spectrum.csv", "text/csv")


def alert_fields(a, checks):
    a["who"] = st.text_input("Відповідальний", a.get("who", ""), key=f"who{a['id']}")
    a["note"] = st.text_area("Коментар", a.get("note", ""), key=f"note{a['id']}")
    old = a.get("done", [False] * len(checks))
    a["done"] = [st.checkbox(c, old[i], key=f"c{a['id']}_{i}") for i, c in enumerate(checks)]
    st.progress(sum(a["done"]) / len(checks), text="Виконання чекліста")
    return a["done"]


def closed_alerts(table):
    st.subheader("Архів закритих тривог")
    table([{"№": a["id"], "Механізм": a["asset"], "Рівень": a["level"],
            "Відповідальний": a.get("who") or "—", "Коментар": a.get("note") or "—"}
           for a in st.session_state.alerts if a["state"] == "Закрита"])


def trends(table, show):
    """Порівняння показників і зміна між двома останніми замірами."""
    frame = history()
    st.subheader("Порівняння показників")
    metric = st.selectbox("Показник", ["Zscore", "Косинус", "Індекс"])
    names = st.multiselect("Механізми", list(st.session_state.assets),
                           default=list(st.session_state.assets))
    fig, rows = go.Figure(), []
    for name in names:
        part = frame[frame["Механізм"] == name]
        fig.add_scatter(x=part["Час"], y=part[metric], name=name, mode="lines+markers")
        if len(part) >= 2:
            change = part[metric].iloc[-1] - part[metric].iloc[-2]
            rows.append({"Механізм": name, "Останнє": part[metric].iloc[-1],
                         "Зміна": f"{change:+.3f}"})
    show(fig, metric, "Час", metric)
    table(rows)


def restore(file):
    s = st.session_state
    try:
        data = pd.read_csv(file, encoding="utf-8-sig")[COLS]
        data["Час"] = pd.to_datetime(data["Час"], format="mixed")
        for col in ["Індекс", "Zscore", "Косинус"]:
            data[col] = pd.to_numeric(data[col])
    except (KeyError, ValueError, TypeError):
        st.error("Це не CSV-звіт цього застосунку.")
        return
    seen = {(r["Час"], r["Механізм"]) for r in s.log}
    new = [r for r in data.dropna().to_dict("records")
           if r["Механізм"] in s.assets and (r["Час"], r["Механізм"]) not in seen]
    s.log += new
    st.success(f"Відновлено записів: {len(new)}")


def journal(table):
    file = st.file_uploader("Відновити журнал із CSV", type="csv")
    if file and st.button("Відновити"):
        restore(file)
    frame = history().iloc[::-1]
    a, b = st.columns(2)
    names = a.multiselect("Механізм", sorted(frame["Механізм"].unique()))
    states = b.multiselect("Статус", ["Норма", "Увага", "Критично"])
    if names:
        frame = frame[frame["Механізм"].isin(names)]
    if states:
        frame = frame[frame["Статус"].isin(states)]
    for col, status in zip(st.columns(3), ["Норма", "Увага", "Критично"]):
        col.metric(status, int((frame["Статус"] == status).sum()), border=True)
    rows = [{**r, "Час": f"{r['Час']:%d.%m.%Y %H:%M}"} for r in frame.to_dict("records")]
    table(rows)
    left, right = st.columns(2)
    left.download_button("Завантажити звіт CSV", frame.to_csv(index=False).encode("utf-8-sig"),
                         "acoustic_report.csv", "text/csv")
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in r.values()) + "</tr>"
                   for r in rows)
    head = "".join(f"<th>{c}</th>" for c in COLS)
    html = (f'<meta charset="utf-8"><h1>Звіт «Акустичний Щит» (демо)</h1>'
            f'<table border="1" cellpadding="6"><tr>{head}</tr>{body}</table>')
    right.download_button("Звіт для друку (HTML)", html, "report.html", "text/html")
