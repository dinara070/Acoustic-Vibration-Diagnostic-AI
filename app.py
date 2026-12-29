"""Акустичний Щит: streamlit run app.py"""
from datetime import datetime, timedelta
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import actions
import extras
import features
import more
import pro
import wow
import ultra
from core import FMAX, analyze, demo, read_wav

st.set_page_config(page_title="Акустичний Щит", page_icon="🩺", layout="wide")
st.markdown("""<style>
.block-container{max-width:1900px;padding:2.5rem}
.logo{display:inline-block;padding:12px 16px;border-radius:14px;background:#10283f;
 border:1px solid #1e4a70;font-size:28px;float:left;margin-right:16px}
.brand{font-size:26px;font-weight:700}
.badge{font-size:14px;color:#fbbf24;border:1px solid #7c5a12;background:#2a2110;
 border-radius:20px;padding:4px 12px;margin-left:8px;white-space:nowrap}
.card{background:#151c2c;border:1px solid #1f2a3d;border-radius:20px;padding:24px;
 min-height:190px;margin-bottom:12px}
.val{font-size:40px;font-weight:700;margin:12px 0}.muted{color:#a8b3c7}
.stButton button{border-radius:12px}
.stButton button[kind="primary"]{background:#10283f;color:#38bdf8;border:1px solid #1e5a85}
.stButton button[kind="tertiary"]{color:#e6edf7;padding:8px 12px}
[data-testid="stPopover"] button{background:linear-gradient(90deg,#f59e0b,#f97316);
 color:#111;border:0;border-radius:16px;min-height:60px;font-weight:700}
.stApp,[data-testid="stHeader"]{background:#0b0f19;color:#e6edf7}
.stApp :is(h1,h2,h3,h4,p,li,label),[data-testid="stPopoverBody"] :is(p,label){color:#e6edf7}
.stApp [data-testid="stCaptionContainer"] p{color:#a8b3c7}
.stApp :is(.stButton,.stDownloadButton,.stFormSubmitButton) button{background:#151c2c;color:#e6edf7;border:1px solid #33425f}
.stApp .stButton button[kind="primary"]{background:#10283f;color:#38bdf8;border-color:#1e5a85}
.stApp .stButton button[kind="tertiary"]{background:transparent;border-color:transparent}
.stApp button p{color:inherit}
.stApp button:disabled{opacity:.45}
[data-baseweb="select"]>div,[data-baseweb="input"],[data-baseweb="base-input"],input,
[data-baseweb="popover"] ul,[role="option"],[data-testid="stPopoverBody"],
[data-testid="stFileUploaderDropzone"],[data-testid="stAudioInput"]>div{
 background:#151c2c!important;color:#e6edf7!important}
[data-testid="stFileUploaderDropzone"] :is(span,small,button){color:#e6edf7;background:#151c2c}
[data-testid="stExpander"] summary{background:#151c2c;color:#e6edf7}
.tbl{background:#151c2c;border:1px solid #1f2a3d;border-radius:20px;padding:8px 16px;
 max-height:520px;overflow:auto;margin-bottom:16px}
.tbl table{width:100%;border-collapse:collapse;margin:0}
.tbl th,.tbl td{border:0!important;border-bottom:1px solid #1f2a3d!important;padding:12px 14px;
 text-align:left;color:#e6edf7;white-space:nowrap}
.tbl th{position:sticky;top:-8px;background:#151c2c;color:#a8b3c7;font-weight:600}
.tbl tr:hover td{background:#1b2438}
.pill{border-radius:20px;padding:3px 12px;font-weight:700;border:1px solid}
.stApp [data-testid="stAlertContainer"]{background:#151c2c!important;border:1px solid #33425f;
 border-left:6px solid #38bdf8;border-radius:14px}
.stApp [data-testid="stAlert"] p{color:#f4f7fb!important;font-size:17px;font-weight:600}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]){background:#10291f!important;border-left-color:#4ade80}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]){background:#2a2110!important;border-left-color:#fbbf24}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]){background:#2d171b!important;border-left-color:#f87171}
.floor{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px;margin-bottom:16px}
.tile{background:linear-gradient(145deg,#182238,#111827);border:1px solid var(--c);border-radius:20px;
 padding:20px;box-shadow:0 0 24px -12px var(--c);transition:transform .2s}
.tile:hover,.card:hover{transform:translateY(-3px)}
.card{transition:transform .2s;background:linear-gradient(145deg,#182238,#121826)}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;background:var(--c);animation:pulse 1.6s infinite}
@keyframes pulse{50%{box-shadow:0 0 0 7px transparent;opacity:.35}}
@media (prefers-reduced-motion:reduce){.dot{animation:none}}
[data-testid="stToast"]{background:#10283f!important;border:1px solid #38bdf8}
[data-testid="stToast"] *{color:#f4f7fb!important}
</style>""", unsafe_allow_html=True)

ROLES = {
    "Механік / Технік": ("Заміри, перевірка вузлів і виконання рекомендацій", "Діагностика"),
    "Інженер з надійності": ("Спектри, еталони, тренди та аналіз причин", "Тренди"),
    "Керівник": ("Стан парку, відкриті тривоги та звіти", "Журнал і звіт"),
}
PAGES = {"Огляд": "home", "Механізми": "precision_manufacturing",
         "Діагностика": "graphic_eq", "Тривоги": "warning",
         "Тренди": "monitoring", "Журнал і звіт": "description"}
SCENARIOS = ["Справний", "Знос / сухе мастило", "Критичний дефект"]
CHECKS = ["Повторити замір у тій самій точці", "Оглянути кріплення та вентиляцію",
          "Перевірити підшипник і мастило", "Після ремонту записати новий еталон"]


def level(ratio):
    return "Норма" if ratio <= 1 else "Увага" if ratio <= 1.6 else "Критично"


def table(rows):
    colors = {"Норма": "#4ade80", "Увага": "#fbbf24", "Критично": "#f87171"}

    def cell(value):
        text = escape(str(value))
        if value in colors:
            text = f'<span class="pill" style="color:{colors[value]}">{text}</span>'
        return f"<td>{text}</td>"

    if not rows:
        st.info("Поки що немає даних.")
        return
    head = "".join(f"<th>{escape(str(k))}</th>" for k in rows[0])
    body = "".join("<tr>" + "".join(map(cell, row.values())) + "</tr>" for row in rows)
    st.markdown(f'<div class="tbl"><table><thead><tr>{head}</tr></thead>'
                f'<tbody>{body}</tbody></table></div>', unsafe_allow_html=True)


def demo_refs():
    return [demo(0, s) for s in range(1, 6)]


def record(name, r, when=None):
    s = st.session_state
    when = when or datetime.now()
    status = level(r["ratio"])
    s.log.append(dict(Час=when, Механізм=name, Індекс=round(float(r["health"]), 1),
                      Статус=status, Zscore=round(r["z"], 1),
                      Косинус=round(r["cos"], 4)))
    if status != "Норма":
        opened = [i for i in s.alerts if i["asset"] == name and i["state"] != "Закрита"]
        if opened:
            opened[0].update(level=status, time=when)
        else:
            s.alerts.append(dict(id=max((i["id"] for i in s.alerts), default=0) + 1, asset=name, level=status,
                                 time=when, state="Нова"))


def measure_demo(name, case, when=None):
    x, sr = demo(case, 100 + len(st.session_state.log))
    record(name, analyze(x, sr, st.session_state.assets[name]["refs"]), when)


s = st.session_state
if "assets" not in s:
    s.log, s.alerts, s.assets = [], [], {}
    seed = [("Кулер ноутбука", "Лабораторія", [0, 0, 0, 0]),
            ("Двигун насоса", "Насосна", [0, 0, 1, 1]),
            ("Витяжний вентилятор", "Майстерня", [0, 0, 0, 2])]
    for name, place, history in seed:
        s.assets[name] = dict(place=place, refs=demo_refs(), demo=True)
        for day, case in enumerate(history):
            measure_demo(name, case, datetime.now() - timedelta(days=3 - day))
    s.page = "Огляд"


def go_to(page):
    s.page = page


def set_role(role):
    s.role = role


def latest():
    return {row["Механізм"]: row for row in sorted(s.log, key=lambda row: row["Час"])}


def card(title, value, note, color="#38bdf8"):
    return (f'<div class="card"><div style="font-size:20px">{title}</div>'
            f'<div class="val" style="color:{color}">{value}</div>'
            f'<div class="muted">{note}</div></div>')


def show(fig, title, xt, yt):
    fig.update_layout(title=title, xaxis_title=xt, yaxis_title=yt, height=360,
                      template="plotly_dark", paper_bgcolor="#151c2c", plot_bgcolor="#151c2c",
                      margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig, theme=None)


ultra.open_from_qr()

# ---------- шапка та меню ----------
head, pick = st.columns([4, 1])
role = pick.selectbox("Роль", list(ROLES), key="role")
head.markdown('<div class="logo">🩺</div><span class="brand">«Акустичний Щит»</span> '
              '— Predictive Maintenance Hub <span class="badge">ДЕМО / СИНТЕТИЧНІ ДАНІ</span>'
              '<div class="muted">Акустична та вібраційна діагностика механізмів</div>',
              unsafe_allow_html=True)
st.caption(f"Фокус ролі: {ROLES[role][0]}")
st.divider()
active = [a for a in s.alerts if a["state"] != "Закрита"]
with st.container(horizontal=True):
    for page, icon in PAGES.items():
        label = f"{page} ({len(active)})" if page == "Тривоги" else page
        st.button(label, key=f"nav_{page}", icon=f":material/{icon}:", on_click=go_to,
                  args=(page,), type="primary" if s.page == page else "tertiary")
st.divider()

title, action = st.columns([4, 1])
title.header(s.page)
with action.popover("⚡ Симулювати інцидент", width="stretch"):
    demos = [n for n, a in s.assets.items() if a["demo"]]
    if demos:
        target = st.selectbox("Механізм", demos, key="sim_asset")
        kind = st.selectbox("Дефект", SCENARIOS[1:], key="sim_kind")
        if st.button("Запустити симуляцію"):
            measure_demo(target, SCENARIOS.index(kind))
            st.rerun()
    else:
        st.write("Усі механізми вже мають власні еталони.")

actions.panel(s.page, measure_demo)

# ---------- сторінки ----------
if s.page == "Огляд":
    last = latest()
    health = np.mean([row["Індекс"] for row in last.values()]) if last else 0
    worst = min(last.values(), key=lambda row: row["Індекс"], default=None)
    cols = st.columns(4)
    cards = [
        ("Індекс стану парку", f"{health:.0f}%", "Середнє за останніми замірами", "#fbbf24"),
        ("Активні тривоги", len(active),
         f"Критичних: {sum(a['level'] == 'Критично' for a in active)}", "#f87171"),
        ("Найгірший вузол", escape(worst["Механізм"]) if worst else "—",
         f"Індекс {worst['Індекс']}%" if worst else "", "#fbbf24"),
        ("Під наглядом", len(s.assets), f"Замірів у журналі: {len(s.log)}", "#38bdf8"),
    ]
    for col, item in zip(cols, cards):
        col.markdown(card(*item), unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("Матриця ролей у єдиній системі")
        st.caption("Натисніть на роль, щоб перемкнути поточну")
        for name, (focus, page) in ROLES.items():
            a, b, c = st.columns([1, 3, 1])
            a.button(name, on_click=set_role, args=(name,),
                     type="primary" if name == role else "secondary")
            b.write(focus)
            c.button(f"Відкрити: {page}", key=f"open_{name}", on_click=go_to, args=(page,))

    extras.overview(table)
    features.route(table)
    pro.overview(table, show)
    wow.live_floor()
    ultra.assistant()
    more.sound_quiz()

elif s.page == "Механізми":
    last = latest()
    table([{"Механізм": n, "Місце": a["place"],
                   "Еталонів": len(a["refs"]),
                   "Статус": last.get(n, {}).get("Статус", "Немає замірів")}
                  for n, a in s.assets.items()])
    with st.form("add", clear_on_submit=True):
        name = st.text_input("Назва нового механізму").strip()
        place = st.text_input("Місце").strip()
        if st.form_submit_button("Додати механізм"):
            if not name or name in s.assets:
                st.error("Введіть унікальну назву.")
            else:
                s.assets[name] = dict(place=place, refs=[], demo=False)
                st.rerun()

    extras.assets_tools()
    pro.passports(table)
    wow.radar(show)
    ultra.qr_labels()
    more.import_assets()

elif s.page == "Діагностика":
    name = st.selectbox("Механізм", list(s.assets), key="diag_asset")
    asset = s.assets[name]
    sources = ["WAV-файл", "Мікрофон"]
    source = st.radio("Джерело", ["Демо"] + sources if asset["demo"] else sources,
                      horizontal=True)
    test = None
    with st.expander("Власний еталон (щонайменше 3 справні записи)",
                     expanded=not asset["refs"]):
        files = st.file_uploader("WAV", type="wav", accept_multiple_files=True,
                                 key=f"refs_{name}")
        mic = st.audio_input("або мікрофон", sample_rate=48000, key=f"mic_{name}")
        if st.button("Додати до еталона"):
            new = [read_wav(f) for f in files + ([mic] if mic else [])]
            if new:
                asset["refs"] = ([] if asset["demo"] else asset["refs"]) + new
                asset["demo"] = False
                st.rerun()
    if source == "Демо":
        case = SCENARIOS.index(st.selectbox("Сценарій", SCENARIOS))
        test = demo(case, 500)
    else:
        file = (st.file_uploader("Запис для перевірки", type="wav", key=f"t_{name}")
                if source == "WAV-файл" else
                st.audio_input("Запис для перевірки", sample_rate=48000, key=f"tm_{name}"))
        test = read_wav(file) if file else None
    if len(asset["refs"]) < 3 or test is None:
        st.info("Потрібні 3 еталони та запис для перевірки.")
    elif any(sr != test[1] for _, sr in asset["refs"]):
        st.error("Еталон і запис мають різну частоту дискретизації.")
    else:
        x, sr = test
        if source != "Демо":
            features.quality(x, sr)
        r = analyze(x, sr, asset["refs"])
        color = {"Норма": "#4ade80", "Увага": "#fbbf24", "Критично": "#f87171"}
        cols = st.columns(4)
        for col, item in zip(cols, [
            ("Індекс здоров’я", f"{r['health']:.0f}%", level(r["ratio"])),
            ("Косинусна подібність", f"{r['cos']:.3f}", "Збіг з еталоном"),
            ("Аномалія Z-score", f"{r['z']:.1f}σ", "Топ-5 відхилень"),
            ("RMS до еталона", f"{r['rms']:.2f}×", f"Центроїд {r['centroid']:.0f} Гц")]):
            col.markdown(card(*item, color[level(r["ratio"])]), unsafe_allow_html=True)
        st.button("Зберегти замір у журнал", on_click=record, args=(name, r), type="primary")
        fig = go.Figure()
        fig.add_scatter(x=r["f"], y=r["ref_amp"], name="Еталон", line_color="#38bdf8")
        fig.add_scatter(x=r["f"], y=r["amp"], name="Запис", line_color="#fb923c")
        show(fig, "Порівняння FFT-спектрів", "Частота, Гц", "Норм. амплітуда")
        left, right = st.columns(2)
        with left:
            n = min(len(x), sr // 10)
            show(go.Figure(go.Scatter(x=np.arange(n) / sr, y=x[:n])),
                 "Осцилограма (перші 0,1 с)", "Час, с", "Амплітуда")
        with right:
            st.subheader("Піки спектра")
            table([{"Частота, Гц": round(float(f)), "Амплітуда": round(float(a), 3)}
                          for f, a in r["peaks"] if f <= FMAX])

        extras.diagnostic(r, x, sr, show)
        pro.lab(name, asset, r, x, sr, table, show)
        wow.sound_3d(name, r, x, sr, show)
        ultra.moving_spectrum(x, sr, show)
        more.bearing(asset, x, sr, table, show)

elif s.page == "Тривоги":
    if not active:
        st.success("Відкритих тривог немає.")
    for a in active:
        with st.container(border=True):
            st.subheader(f"#{a['id']} {a['asset']}: {a['level']}")
            st.caption(f"{a['time']:%d.%m.%Y %H:%M}. Стан: {a['state']}")
            done = extras.alert_fields(a, CHECKS)
            left, right = st.columns(2)
            if a["state"] == "Нова":
                left.button("Взяти в роботу", key=f"w{a['id']}",
                            on_click=a.update, kwargs={"state": "В роботі"})
            right.button("Закрити тривогу", key=f"x{a['id']}", disabled=not all(done),
                         on_click=a.update, kwargs={"state": "Закрита"})

    extras.closed_alerts(table)
    pro.work_orders(table)
    wow.kanban()
    ultra.troubleshooter(table)
    more.five_why()

elif s.page == "Тренди":
    fig = go.Figure()
    frame = extras.history()
    for name, part in frame.groupby("Механізм"):
        fig.add_scatter(x=part["Час"], y=part["Індекс"], name=name, mode="lines+markers")
    fig.add_hline(y=80, line_dash="dash", line_color="#fbbf24")
    show(fig, "Індекс здоров’я в часі (пунктир: межа норми)", "Час", "%")
    extras.trends(table, show)
    pro.forecast(table, show)
    wow.simulator(show)
    ultra.anomaly_map(show)
    more.threshold(show)

else:
    extras.journal(table)
    pro.backup()
    wow.executive_report()
    ultra.handover()
    more.repairs(table)
    features.repair_effect(table)
