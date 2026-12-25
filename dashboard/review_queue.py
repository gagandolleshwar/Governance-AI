"""Review queue: read the riskiest answers first, and save what you decide.

Open it from the menu on the left:

    streamlit run dashboard/app.py
"""

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.review import demo, store  # noqa: E402
from src.review.scorer import Scorer  # noqa: E402

BLUE = "#257de0"

st.set_page_config(page_title="Review queue", layout="wide")


@st.cache_resource(show_spinner="Getting the scorer ready. This takes about 15 seconds the first time.")
def scorer() -> Scorer:
    return Scorer()


def save(answer_id: int, bad: bool) -> None:
    log.decide(answer_id, bad, st.session_state.get(f"note-{answer_id}", ""))
    st.session_state["last"] = answer_id


def skip(answer_id: int) -> None:
    st.session_state.setdefault("skipped", []).append(answer_id)


def undo(answer_id: int, note: str) -> None:
    log.undo(answer_id)
    st.session_state[f"note-{answer_id}"] = note  # so that it does not have to be typed again
    st.session_state.pop("last", None)


log = store.Store()
df = log.answers()

with st.sidebar:
    share = st.slider("Share of answers you have time to read", 5, 100, 20, 5, format="%d%%") / 100
    st.write(
        "The score estimates the chance that a person would call the answer bad. It looks at words and simple "
        "text features. It does not check facts, and it was only tested on ChatGPT answers from 2023."
    )

st.title("Review queue")
st.write("Read the riskiest AI answers first, and mark each one as fine or bad.")


def offer_demo() -> None:
    if demo.SOURCE not in set(df.source) and st.button("Load 200 real ChatGPT answers", type="primary"):
        demo.fill(log, scorer())
        st.rerun()


if df.empty:
    st.info("There are no answers yet. Load real ones to try the page, or send your own to the API.")
    offer_demo()
    st.stop()

now, left = store.summary(df, share), store.queue(df, share)
missed = f"{now['random_bad']} of {now['random_read']}" if now["random_read"] else "none yet"
for column, (label, value, note) in zip(st.columns(4), [
    ("Left to read", now["left"], f"Out of {now['logged']} answers. This includes a few picked at random."),
    ("Read", now["read"], "Answers you have decided on."),
    ("Bad ones found", now["bad"], "Answers you marked as bad."),
    ("Bad in random checks", missed,
     "Answers with a lower score that you read only because they were picked at random. "
     "They show what the score misses. Keep the share the same while you read, or this can be off."),
]):
    column.metric(label, value, help=note)

read_tab, done_tab, days_tab = st.tabs(["Read next", "Your decisions", "By day"])

with read_tab:
    last = df[(df.id == st.session_state.get("last")) & df.bad.notna()]
    if len(last):
        row = last.iloc[0]
        line = f"Saved answer {row.id} as **{'bad' if row.bad else 'fine'}**."
        if pd.notna(row.known_bad):
            line += f" The people who labeled this set said **{'bad' if row.known_bad else 'fine'}**."
        message, button = st.columns([5, 1])
        message.success(line)
        button.button("Undo", on_click=undo, args=(int(row.id), row.note))

    if left.empty:
        st.success("You have read everything in the queue. To read more, raise the share on the left.")
        offer_demo()
    else:
        # Skipped answers come back at the end, in the order they were skipped.
        skipped = {number: place for place, number in enumerate(st.session_state.get("skipped", []), start=1)}
        row = left.loc[left.id.map(lambda number: skipped.get(number, 0)).idxmin()]
        st.subheader("Question")
        st.text(row.prompt)
        st.subheader("Answer")
        st.text(row.response)
        st.text_input("Note (optional)", key=f"note-{row.id}")
        fine, bad, later, _ = st.columns([1, 1, 1, 1])
        # Both choices look the same, so that the page does not lean toward one of them.
        fine.button("Mark as fine", on_click=save, args=(int(row.id), False), shortcut="F", width="stretch")
        bad.button("Mark as bad", on_click=save, args=(int(row.id), True), shortcut="B", width="stretch")
        later.button("Skip for now", on_click=skip, args=(int(row.id),), shortcut="S", width="stretch")
        # Closed at first, so the score does not make up the reader's mind.
        with st.expander("Why is this in the queue?"):
            if store.in_top(df, share)[row.name]:
                st.write(f"The score puts the chance that it is bad at **{row.risk:.0%}**.")
                for reason in row.reasons:
                    st.write(f"- {reason}")
            else:
                st.write(f"It was picked at random. The score puts the chance that it is bad at only {row.risk:.0%}.")
            if row.checks:
                st.write("What the AI checks said. They did not affect the order:")
                for name, said in row.checks.items():
                    st.write(f"- {name}: {said}")

with done_tab:
    done = df[df.bad.notna()].sort_values("decided_at", ascending=False)
    if done.empty:
        st.info("Nothing here yet. Your decisions show up as you make them.")
    else:
        shown = done.assign(you_said=done.bad.map({1: "bad", 0: "fine"}))
        columns = ["id", "you_said", "risk", "note", "prompt", "response"]
        if done.known_bad.notna().any():
            shown["labelers_said"] = done.known_bad.map({1: "bad", 0: "fine"})
            columns.insert(2, "labelers_said")
            known = done[done.known_bad.notna()]
            st.write(f"You agree with the people who labeled this set on "
                     f"**{int((known.bad == known.known_bad).sum())} of {len(known)}** answers.")
        st.dataframe(shown[columns], hide_index=True, column_config={
            "risk": st.column_config.NumberColumn("score", format="percent"), "you_said": "you said",
            "labelers_said": "labelers said", "prompt": "question", "response": "answer"})
        st.download_button("Download decisions", shown[columns].to_csv(index=False), "decisions.csv", "text/csv")

with days_tab:
    days = store.by_day(df, share)
    if len(days) > 1:
        fig = go.Figure()
        fig.add_scatter(x=days.day, y=days.average_risk, mode="lines+markers", line=dict(color=BLUE, width=2),
                        marker=dict(size=8), customdata=days.logged,
                        hovertemplate="%{x|%b %d}: %{y:.1%} on average, %{customdata} answers<extra></extra>")
        fig.update_layout(template="plotly_white", height=320, margin=dict(t=30, b=10, l=10, r=10),
                          title="Average score of the answers logged each day",
                          yaxis=dict(tickformat=".0%", rangemode="tozero"))
        st.plotly_chart(fig)
    st.dataframe(days, hide_index=True, column_config={
        "average_risk": st.column_config.NumberColumn("average score", format="percent"),
        "random_checks_read": "random checks read", "random_checks_bad": "random checks bad"})
    if len(days) == 1:
        st.caption("There is only one day so far. A trend shows up once answers come in on more days.")
