"""How the assistant is doing over time, and whether a new version made it worse."""

import json

import plotly.graph_objects as go
import streamlit as st

import shop
from src.support import export, watch

BLUE, ORANGE = "#257de0", "#f47230"

desk = shop.desk()
lines = desk.history.lines()
df = watch.answers(lines)
st.title("Watch")
st.write("How the assistant is doing, worked out from the history.")
if df.empty:
    st.info("There is nothing to watch yet. Ask a question on the Ask page first.")
    st.stop()


def length(seconds) -> str:
    if seconds is None or seconds != seconds:
        return "no data"
    for size, name in ((86400, "days"), (3600, "hours"), (60, "min")):
        if seconds >= size:
            return f"{seconds / size:.1f} {name}"
    return f"{seconds:.1f} s"


held = df[df.result == "Held"]
a, b, c, d = st.columns(4)
a.metric("Answers", len(df))
b.metric("Held for a person", f"{len(held) / len(df):.0%}")
c.metric("Typical time to answer", length(df.answer_seconds[~df.saved].median()))
d.metric("Typical wait for a person", length(held.review_seconds.median()))
if df.saved.any():
    st.caption("Saved answers come back at once, so they don't count in the times.")

st.subheader("Each version of the assistant")
versions = watch.by_version(df, lines)
st.dataframe({
    "Version": versions.index,
    "Answers": versions.answers,
    "Held": [f"{r.held} ({r.held_share:.0%})" if r.answers else "" for r in versions.itertuples()],
    "Time to answer": [length(s) for s in versions.seconds],
    "Random checks, bad": [f"{r.random_bad} of {r.random_read}" for r in versions.itertuples()],
    "Saved tests, passed": [f"{r.tests_passed} of {r.tests}" if r.tests else "not run"
                            for r in versions.itertuples()],
}, hide_index=True, width="stretch")
st.caption("Questions that no help page fits never reach the assistant, so they are not in this table. "
           "With few answers, a difference between two versions can be luck.")


def bars(fig: go.Figure, height: int, **layout) -> None:
    fig.update_layout(template="plotly_white", height=height, margin=dict(t=30, b=10, l=10, r=30), bargap=0.45,
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, traceorder="normal"), **layout)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


left, right = st.columns(2)
with left:
    st.subheader("Answers per day")
    days = df.groupby(["day", "result"]).size().unstack(fill_value=0).reindex(columns=["Sent", "Held"], fill_value=0)
    fig = go.Figure([go.Bar(x=days.index, y=days[name], name=name, width=min(0.55, 0.15 * len(days)), marker=dict(
        color=color, line=dict(color="white", width=2)), hovertemplate=f"%{{x}}<br>{name}: %{{y}}<extra></extra>")
        for name, color in (("Sent", BLUE), ("Held", ORANGE))])
    bars(fig, 300, barmode="stack", xaxis=dict(type="category"), yaxis=dict(rangemode="tozero", tickformat="d"))
with right:
    st.subheader("Why answers were held")
    why = watch.reasons(held).sort_values()
    fig = go.Figure(go.Bar(x=why.values, y=why.index, orientation="h", text=why.values, textposition="outside",
                           cliponaxis=False, marker_color=BLUE, hovertemplate="%{y}: %{x}<extra></extra>"))
    bars(fig, 300, xaxis=dict(visible=False), yaxis=dict(automargin=True))

st.subheader("Use it in other tools")
st.write("The same history in the OpenTelemetry format. It has times, counts, versions and results, "
         "but no questions, answers or names.")
for column, (kind, body) in zip(st.columns(2), export.otlp(lines, desk.history.path).items()):
    column.download_button(f"Download the {kind}", json.dumps(body), f"{kind}.json", "application/json")
