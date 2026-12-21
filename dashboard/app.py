"""Governance console: which answers would the detector flag, and where is it wrong?

    streamlit run dashboard/app.py

Every score comes from results/heldout_predictions.csv. Each answer was scored by
a model that never saw its prompt, so the errors here are held-out errors.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import detection as det  # noqa: E402

BLUE, ORANGE, AQUA, MUTED, FADED = "#257de0", "#f47230", "#00b894", "#666666", "#dcdcdc"
TABLE = ["record_id", "domain", "complexity", "quality_label", "predicted_label", "score", "prompt", "response"]

st.set_page_config(page_title="AI Governance Console", layout="wide")


@st.cache_data
def load() -> pd.DataFrame:
    raw = pd.read_csv(ROOT / "data/raw/master_dataset_1200records.csv")
    held = pd.read_csv(ROOT / "results/heldout_predictions.csv")
    clusters = pd.read_csv(ROOT / "data/processed/cluster_assignments.csv")
    points = pd.read_csv(ROOT / "data/processed/embeddings_2d.csv")
    df = raw[["record_id", "prompt_id", "prompt", "response", "domain", "complexity",
              "quality_label", "response_length"]]
    for part, columns in [
        (held, ["predicted_label", "score"]),
        (clusters, ["cluster_id"]),
        (points, ["tsne_x", "tsne_y"]),
    ]:
        df = df.merge(part[["record_id", *columns]], on="record_id", validate="one_to_one")
    return df.assign(bad=det.is_bad(df.quality_label))


@st.cache_data
def curve(labels: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame([det.rates_at(labels, score, t) for t in np.linspace(0, 1, 101)])


def percent(value: float) -> str:
    return "n/a" if np.isnan(value) else f"{value:.1%}"


def style(fig: go.Figure, height: int = 380, **layout) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(t=50, b=10, l=10, r=10),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), **layout,
    )
    return fig


def answer_table(part: pd.DataFrame, key: str) -> None:
    """Show a table. Picking a row shows the full prompt and answer below it.

    The key includes the threshold and filters, so a change clears the selection.
    Otherwise the picked row number would point at a different answer.
    """
    key = f"{key}-{threshold}-{domains}-{levels}"
    event = st.dataframe(
        part[TABLE], hide_index=True, height=360, key=key,
        on_select="rerun", selection_mode="single-row",
        column_config={"score": st.column_config.NumberColumn(format="%.2f")},
    )
    picked = event.selection.rows
    if picked and picked[0] < len(part):
        row = part.iloc[picked[0]]
        st.markdown(f"**{row.record_id}** labelled `{row.quality_label}`, "
                    f"predicted `{row.predicted_label}`, score {row.score:.2f}")
        st.text(f"Prompt: {row.prompt}\n\nAnswer: {row.response}")
    elif len(part):
        st.caption("Select a row to read the full answer.")


df = load()

with st.sidebar:
    st.title("AI Governance Console")
    threshold = st.slider(
        "Flag an answer when its score is at least", 0.0, 1.0, 0.5, 0.01,
        help="The score is the model's probability that the answer is incorrect or needs review.",
    )
    domains = st.multiselect("Domain", sorted(df.domain.unique()), sorted(df.domain.unique()))
    levels = st.multiselect("Complexity", ["low", "medium", "high"], ["low", "medium", "high"])
    st.caption(
        "Logistic regression on 16 features. Every score is held out: "
        "the model never saw that prompt in training."
    )

view = df[df.domain.isin(domains) & df.complexity.isin(levels)]
if view.empty:
    st.info("No answers match these filters. Pick at least one domain and one complexity level.")
    st.stop()

flagged = view.score >= threshold
now = det.rates_at(view.quality_label.to_numpy(), view.score.to_numpy(), threshold)

for column, (label, value, note) in zip(st.columns(5), [
    ("Answers flagged", f"{now['flagged']} of {len(view)}", "Answers a person would need to check."),
    ("Bad answers caught", percent(now["recall"]), "Share of incorrect and needs_review answers that are flagged."),
    ("Flags that are right", percent(now["precision"]), "Share of flagged answers that are really bad."),
    ("Correct answers flagged", percent(now["fpr_correct"]), "False alarms on fully correct answers."),
    ("Partial answers flagged", percent(now["fpr_partial"]), "False alarms on true but incomplete answers."),
]):
    column.metric(label, value, help=note)

detector, flags, mistakes, topics, everything = st.tabs(
    ["Threshold", "Flagged answers", "Mistakes", "Embedding map", "All answers"]
)

with detector:
    left, right = st.columns([3, 2])
    with left:
        st.subheader("What each threshold costs")
        rates = curve(view.quality_label.to_numpy(), view.score.to_numpy())
        fig = go.Figure()
        for column, name, color in [
            ("recall", "Bad answers caught", BLUE),
            ("fpr_partial", "Partial answers flagged", ORANGE),
            ("fpr_correct", "Correct answers flagged", AQUA),
        ]:
            fig.add_scatter(x=rates.threshold, y=rates[column], name=name, line=dict(color=color, width=2))
        fig.add_vline(x=threshold, line=dict(color=MUTED, width=1.5, dash="dash"))
        st.plotly_chart(style(
            fig, hovermode="x unified", xaxis=dict(title="Threshold", hoverformat=".2f"),
            yaxis=dict(tickformat=".0%", title="Share of that group", range=[-0.02, 1.02]),
        ))
    with right:
        st.subheader("Can the score be trusted?")
        table = det.calibration_table(view.bad.to_numpy(), view.score.to_numpy())
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
                        line=dict(color=MUTED, width=1.5, dash="dash"), hoverinfo="skip")
        fig.add_scatter(x=table.mean_score, y=table.actual_rate, mode="lines+markers", name="Detector",
                        line=dict(color=BLUE, width=2), marker=dict(size=9), customdata=table.answers,
                        hovertemplate="score %{x:.2f}<br>really bad %{y:.0%}<br>%{customdata} answers<extra></extra>")
        st.plotly_chart(style(
            fig, xaxis=dict(title="Average score", range=[0, 1]),
            yaxis=dict(tickformat=".0%", title="Share that was really bad", range=[-0.02, 1.02]),
        ))

with flags:
    part = view[flagged].sort_values("score", ascending=False)
    st.subheader(f"{len(part)} answers flagged at {threshold:.2f}")
    answer_table(part, "flags")
    st.download_button("Download flagged answers", part[TABLE].to_csv(index=False), "flagged_answers.csv", "text/csv")

with mistakes:
    alarms = view[flagged & (view.quality_label == "correct")].sort_values("score", ascending=False)
    missed = view[~flagged & (view.quality_label == "incorrect")].sort_values("score")
    st.subheader(f"Correct answers that were flagged ({len(alarms)})")
    answer_table(alarms, "alarms")
    st.subheader(f"Wrong answers that were missed ({len(missed)})")
    answer_table(missed, "missed")

    st.subheader("Where the mistakes are")
    length = pd.cut(view.response_length, [0, 100, 200, 300, 10_000],
                    labels=["up to 100", "101 to 200", "201 to 300", "over 300"])
    by = st.selectbox("Split by", ["answer length", "domain", "complexity"])
    keys = length if by == "answer length" else view[by]
    rows = []
    for name, group in view.groupby(keys, observed=True):
        r = det.rates_at(group.quality_label.to_numpy(), group.score.to_numpy(), threshold)
        rows.append({
            by: name,
            "correct answers": int((group.quality_label == "correct").sum()),
            "correct answers flagged": percent(r["fpr_correct"]),
            "bad answers": int(group.bad.sum()),
            "bad answers caught": percent(r["recall"]),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Length is measured in characters.")

with topics:
    st.subheader("Embeddings group answers by topic, not by quality")
    left, right = st.columns(2)
    field = left.selectbox("Highlight by", ["domain", "quality_label", "cluster_id"])
    value = right.selectbox("Group", sorted(view[field].unique()), index=view[field].nunique() - 1)
    on = view[field] == value
    fig = go.Figure()
    for part, name, color, size in [
        (view[~on], "Other answers", FADED, 5), (view[on], str(value), BLUE, 7),
    ]:
        fig.add_scatter(
            x=part.tsne_x, y=part.tsne_y, mode="markers", name=name, marker=dict(color=color, size=size),
            text=part.prompt.str.slice(0, 80), customdata=part.quality_label,
            hovertemplate="%{text}<br>%{customdata}<extra></extra>",
        )
    st.plotly_chart(style(fig, 520, xaxis=dict(visible=False), yaxis=dict(visible=False)))
    st.caption("t-SNE map of MiniLM embeddings. Try each domain, then each quality label.")

with everything:
    st.subheader(f"{len(view)} answers")
    answer_table(view, "all")
