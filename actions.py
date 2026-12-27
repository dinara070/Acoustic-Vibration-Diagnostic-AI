"""Панель швидких дій і чекліст на кожній сторінці."""
from datetime import datetime, timedelta

import numpy as np
import streamlit as st

TASKS = {
    "Огляд": ["Переглянути критичні вузли", "Обговорити план на зміну"],
    "Механізми": ["Перевірити паспорти", "Наклеїти QR-коди"],
    "Діагностика": ["Притиснути мікрофон у тій самій точці", "Прибрати сторонній шум"],
    "Тривоги": ["Призначити відповідальних", "Перевірити прострочені"],
    "Тренди": ["Знайти вузли з падінням індексу", "Запланувати повторні заміри"],
    "Журнал і звіт": ["Зберегти резервну копію", "Надіслати звіт керівнику"],
}
CASES = ["Справний", "Знос", "Критичний"]


def walk(measure):
    s = st.session_state
    names = [n for n, a in s.assets.items() if a["demo"]]
    for n in names:
        measure(n, 0)
    st.toast(f"Обхід завершено: {len(names)} замірів (демо, справний сценарій)")


def take_all():
    new = [a for a in st.session_state.alerts if a["state"] == "Нова"]
    for a in new:
        a["state"] = "В роботі"
    st.toast(f"Взято в роботу: {len(new)}")


def reset():
    st.session_state.clear()


def duplicate():
    s = st.session_state
    src = s.act_copy
    name, i = f"{src} (копія)", 2
    while name in s.assets:
        name, i = f"{src} (копія {i})", i + 1
    s.assets[name] = {**s.assets[src], "refs": list(s.assets[src]["refs"])}
    st.toast(f"Створено: {name}")


def series(measure, count):
    s = st.session_state
    for _ in range(count):
        measure(s.act_asset, CASES.index(s.act_case))
    st.toast(f"Збережено замірів: {count}")


def week(measure):
    s = st.session_state
    for name, a in s.assets.items():
        if a["demo"]:
            for day in range(7, 0, -1):
                case = int(np.random.default_rng(day + len(s.log)).random() > 0.85)
                measure(name, case, datetime.now() - timedelta(days=day))
    st.toast("Додано тиждень синтетичної історії")


def escalate():
    late = [a for a in st.session_state.alerts if a["state"] != "Закрита"
            and datetime.now() - a["time"] > timedelta(hours=24)]
    for a in late:
        a["level"] = "Критично"
    st.toast(f"Підвищено прострочених: {len(late)}")


def undo_last():
    if st.session_state.log:
        st.session_state.log.pop()
        st.toast("Останній доданий замір видалено (тривоги не змінено)")


def clear_archive():
    s = st.session_state
    s.alerts = [a for a in s.alerts if a["state"] != "Закрита"]
    st.toast("Архів очищено")


def clear_log():
    st.session_state.log = []
    st.session_state.sure_log = False
    st.toast("Журнал очищено")


def add_task(page):
    s = st.session_state
    text = s[f"new_{page}"].strip()
    if text:
        s.next_task += 1
        s.tasks[page].append(dict(id=s.next_task, text=text, done=False))
        s[f"new_{page}"] = ""


def drop_done(page):
    s = st.session_state
    s.tasks[page] = [t for t in s.tasks[page] if not t["done"]]


def checklist(page):
    s = st.session_state
    if "tasks" not in s:
        s.tasks, s.next_task = {}, 0
        for p, items in TASKS.items():
            s.tasks[p] = []
            for text in items:
                s.next_task += 1
                s.tasks[p].append(dict(id=s.next_task, text=text, done=False))
    for t in s.tasks[page]:
        key = f"task{t['id']}"
        s.setdefault(key, t["done"])
        t["done"] = st.checkbox(t["text"], key=key)
    done = sum(t["done"] for t in s.tasks[page])
    total = len(s.tasks[page])
    st.progress(done / total if total else 0.0, text=f"Виконано {done} з {total}")
    st.text_input("Новий пункт (Enter — додати)", key=f"new_{page}",
                  on_change=add_task, args=(page,))
    st.button("Прибрати виконані", on_click=drop_done, args=(page,), disabled=not done)


def buttons(page, measure):
    s = st.session_state
    if page == "Огляд":
        st.button("▶ Провести обхід", on_click=walk, args=(measure,), type="primary")
        st.button("Взяти всі нові тривоги в роботу", on_click=take_all)
        sure = st.checkbox("Дозволити скидання всіх даних", key="sure_reset")
        st.button("Скинути демо", on_click=reset, disabled=not sure)
    elif page == "Механізми":
        st.selectbox("Зразок", list(s.assets), key="act_copy")
        st.button("Дублювати механізм", on_click=duplicate, type="primary")
    elif page == "Діагностика":
        demos = [n for n, a in s.assets.items() if a["demo"]]
        if demos:
            st.selectbox("Демо-механізм", demos, key="act_asset")
            st.radio("Сценарій заміру", CASES, key="act_case", horizontal=True)
            st.button("Заміряти й зберегти", on_click=series, args=(measure, 1), type="primary")
            st.button("Серія з 5 замірів", on_click=series, args=(measure, 5))
        else:
            st.write("Демо-механізмів немає.")
    elif page == "Тривоги":
        st.button("Взяти все в роботу", on_click=take_all, type="primary")
        st.button("Підвищити прострочені понад добу", on_click=escalate)
        st.button("Очистити архів", on_click=clear_archive)
    elif page == "Тренди":
        st.button("Згенерувати тиждень історії", on_click=week, args=(measure,), type="primary")
        st.button("Скасувати останній замір", on_click=undo_last)
    else:
        st.button("Скасувати останній замір", on_click=undo_last, key="undo_journal")
        sure = st.checkbox("Дозволити очищення журналу", key="sure_log")
        st.button("Очистити журнал", on_click=clear_log, disabled=not sure)


def panel(page, measure):
    with st.expander("⚡ Швидкі дії та пункти", expanded=True):
        left, right = st.columns(2)
        with left:
            buttons(page, measure)
        with right:
            checklist(page)
