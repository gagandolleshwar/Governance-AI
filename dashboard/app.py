"""
Phase 10 — AI Governance Console (Streamlit Dashboard)
========================================================
Run: streamlit run dashboard/app.py
"""

import os, sys, pickle, re
from collections import Counter

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Path setup ────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# ── Streamlit page config ─────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Governance Console",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main { background: #0f1117; }

.kpi-card {
    background: linear-gradient(135deg, #1e2130, #252a3d);
    border: 1px solid #2d3250;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}
.kpi-value { font-size: 2.2rem; font-weight: 700; color: #e0e6f8; }
.kpi-label { font-size: 0.82rem; color: #8892b0; margin-top: 4px; letter-spacing: 0.04em; text-transform: uppercase; }
.kpi-delta { font-size: 0.9rem; font-weight: 600; margin-top: 6px; }

.section-header {
    font-size: 1.35rem; font-weight: 600; color: #c9d1f0;
    border-left: 3px solid #6c63ff; padding-left: 12px;
    margin: 28px 0 16px 0;
}

.badge-correct      { background:#1a3a2a; color:#4ade80; border-radius:6px; padding:2px 10px; font-size:0.8rem; font-weight:600; }
.badge-incorrect    { background:#3a1a1a; color:#f87171; border-radius:6px; padding:2px 10px; font-size:0.8rem; font-weight:600; }
.badge-partial      { background:#1a2a3a; color:#60a5fa; border-radius:6px; padding:2px 10px; font-size:0.8rem; font-weight:600; }
.badge-needs_review { background:#3a2a1a; color:#fbbf24; border-radius:6px; padding:2px 10px; font-size:0.8rem; font-weight:600; }

.stTabs [data-baseweb="tab"] {
    font-size: 0.95rem; font-weight: 500; padding: 10px 24px;
    border-radius: 8px 8px 0 0;
}
</style>
""", unsafe_allow_html=True)

# ── Color maps ────────────────────────────────────────────────────────────
LABEL_COLORS = {
    "correct":      "#4ade80",
    "partial":      "#60a5fa",
    "incorrect":    "#f87171",
    "needs_review": "#fbbf24",
}
LABEL_ORDER = ["correct", "partial", "incorrect", "needs_review"]


# ════════════════════════════════════════════════════════════════════════════
# Data Loading (cached)
# ════════════════════════════════════════════════════════════════════════════

@st.cache_data
def load_data():
    raw       = pd.read_csv(os.path.join(ROOT, "data/raw/master_dataset_1200records.csv"))
    features  = pd.read_csv(os.path.join(ROOT, "data/processed/features_dataset.csv"))
    clusters  = pd.read_csv(os.path.join(ROOT, "data/processed/cluster_assignments.csv"))
    coords_2d = pd.read_csv(os.path.join(ROOT, "data/processed/embeddings_2d.csv"))
    return raw, features, clusters, coords_2d


@st.cache_resource
def load_best_model():
    path = os.path.join(ROOT, "outputs/models/svm.pkl")
    with open(path, "rb") as f:
        payload = pickle.load(f)
    return payload


@st.cache_data
def build_master(raw, features, clusters, coords_2d, _payload):
    """Join all datasets and add model predictions."""
    FEATURE_COLS = [
        "response_length", "prompt_length", "length_ratio", "word_count",
        "keyword_overlap_ratio", "hedge_word_count", "negation_count",
        "contains_numeric", "flesch_reading_ease",
        "domain_science", "domain_math", "domain_history", "domain_general_knowledge",
        "complexity_low", "complexity_medium", "complexity_high",
    ]

    model   = _payload["model"]
    scaler  = _payload["scaler"]
    le      = _payload["label_encoder"]

    X = features[FEATURE_COLS].values.astype(np.float32)
    X_scaled = scaler.transform(X)
    y_pred_enc = model.predict(X_scaled)
    predicted_labels = le.inverse_transform(y_pred_enc)

    df = raw.copy()
    df["predicted_label"] = predicted_labels
    df["cluster_id"]      = clusters["cluster_id"].values
    df["tsne_x"]          = coords_2d["tsne_x"].values
    df["tsne_y"]          = coords_2d["tsne_y"].values
    df["umap_x"]          = coords_2d["umap_x"].values
    df["umap_y"]          = coords_2d["umap_y"].values
    df["flagged"]         = df["quality_label"].isin(["incorrect", "needs_review"])
    return df


# ════════════════════════════════════════════════════════════════════════════
# Load everything
# ════════════════════════════════════════════════════════════════════════════

raw, features, clusters, coords_2d = load_data()
payload = load_best_model()
df = build_master(raw, features, clusters, coords_2d, payload)


# ════════════════════════════════════════════════════════════════════════════
# Sidebar
# ════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🔬 AI Governance Console")
    st.markdown("**Model:** SVM (RBF) · Test F1 = 0.622")
    st.markdown("**Dataset:** 1,200 records · 4 quality classes")
    st.divider()

    st.markdown("### Filters")
    sel_domain = st.multiselect(
        "Domain",
        options=sorted(df["domain"].unique()),
        default=sorted(df["domain"].unique()),
    )
    sel_complexity = st.multiselect(
        "Complexity",
        options=sorted(df["complexity"].unique()),
        default=sorted(df["complexity"].unique()),
    )
    sel_label = st.multiselect(
        "Quality Label",
        options=LABEL_ORDER,
        default=LABEL_ORDER,
    )
    if "prompt_type" in df.columns:
        sel_ptype = st.multiselect(
            "Prompt Type",
            options=sorted(df["prompt_type"].unique()),
            default=sorted(df["prompt_type"].unique()),
        )
    else:
        sel_ptype = None

    st.divider()
    st.caption("Phases 4–10 · AI Governance Project")

# Apply global filter
mask = (
    df["domain"].isin(sel_domain) &
    df["complexity"].isin(sel_complexity) &
    df["quality_label"].isin(sel_label)
)
if sel_ptype is not None:
    mask &= df["prompt_type"].isin(sel_ptype)
df_f = df[mask].copy()


# ════════════════════════════════════════════════════════════════════════════
# Tabs
# ════════════════════════════════════════════════════════════════════════════

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "🔍 Response Explorer",
    "🚩 Flagged Responses",
    "🌐 Cluster Explorer",
    "❌ Failure Analysis",
])


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ════════════════════════════════════════════════════════════════════════════

with tab1:
    st.markdown('<div class="section-header">Dataset Overview</div>', unsafe_allow_html=True)

    total       = len(df_f)
    pct_correct = (df_f["quality_label"] == "correct").mean() * 100
    pct_flagged = df_f["flagged"].mean() * 100
    pct_review  = (df_f["quality_label"] == "needs_review").mean() * 100
    pct_partial = (df_f["quality_label"] == "partial").mean() * 100

    c1, c2, c3, c4, c5 = st.columns(5)
    kpis = [
        (c1, str(total),             "Total Records",       "#6c63ff"),
        (c2, f"{pct_correct:.1f}%",  "✅ Correct",          "#4ade80"),
        (c3, f"{pct_partial:.1f}%",  "🔵 Partial",          "#60a5fa"),
        (c4, f"{pct_review:.1f}%",   "🟡 Needs Review",     "#fbbf24"),
        (c5, f"{pct_flagged:.1f}%",  "🚩 Flagged",          "#f87171"),
    ]
    for col, val, lbl, color in kpis:
        col.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value" style="color:{color}">{val}</div>
            <div class="kpi-label">{lbl}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown('<div class="section-header">Quality Label Distribution</div>', unsafe_allow_html=True)
        label_counts = df_f["quality_label"].value_counts().reindex(LABEL_ORDER).fillna(0)
        fig = px.bar(
            x=label_counts.index, y=label_counts.values,
            color=label_counts.index,
            color_discrete_map=LABEL_COLORS,
            labels={"x": "Quality Label", "y": "Count"},
            template="plotly_dark",
        )
        fig.update_layout(showlegend=False, margin=dict(t=10, b=10), height=320)
        fig.update_traces(marker_line_width=0, opacity=0.9)
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.markdown('<div class="section-header">Domain Distribution by Quality</div>', unsafe_allow_html=True)
        domain_cross = df_f.groupby(["domain", "quality_label"]).size().reset_index(name="count")
        fig2 = px.bar(
            domain_cross, x="domain", y="count", color="quality_label",
            color_discrete_map=LABEL_COLORS,
            barmode="stack",
            template="plotly_dark",
            labels={"domain": "Domain", "count": "Count", "quality_label": "Label"},
            category_orders={"quality_label": LABEL_ORDER},
        )
        fig2.update_layout(margin=dict(t=10, b=10), height=320, legend_title="Quality Label")
        st.plotly_chart(fig2, use_container_width=True)

    # Complexity breakdown
    st.markdown('<div class="section-header">Complexity Breakdown</div>', unsafe_allow_html=True)
    comp_cross = df_f.groupby(["complexity", "quality_label"]).size().reset_index(name="count")
    fig3 = px.bar(
        comp_cross, x="complexity", y="count", color="quality_label",
        color_discrete_map=LABEL_COLORS, barmode="group",
        template="plotly_dark",
        category_orders={"complexity": ["low", "medium", "high"], "quality_label": LABEL_ORDER},
        labels={"complexity": "Complexity", "count": "Count"},
    )
    fig3.update_layout(margin=dict(t=10, b=10), height=280, legend_title="Quality Label")
    st.plotly_chart(fig3, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — RESPONSE EXPLORER
# ════════════════════════════════════════════════════════════════════════════

with tab2:
    st.markdown('<div class="section-header">Response Explorer</div>', unsafe_allow_html=True)
    st.caption(f"Showing {len(df_f):,} records matching current filters")

    show_cols = ["record_id", "prompt_id", "domain", "complexity",
                 "quality_label", "quality_score", "predicted_label", "cluster_id"]
    if "prompt_type" in df_f.columns:
        show_cols.insert(4, "prompt_type")

    display_df = df_f[show_cols].copy()
    display_df["prompt_snippet"]   = df_f["prompt"].str[:80] + "…"
    display_df["response_snippet"] = df_f["response"].str[:100] + "…"

    # Color rows by quality_label
    def color_label(val):
        colors = {
            "correct":      "background-color:#1a3a2a; color:#4ade80",
            "partial":      "background-color:#1a2a3a; color:#60a5fa",
            "incorrect":    "background-color:#3a1a1a; color:#f87171",
            "needs_review": "background-color:#3a2a1a; color:#fbbf24",
        }
        return colors.get(val, "")

    styled = display_df.style.applymap(color_label, subset=["quality_label", "predicted_label"])
    st.dataframe(styled, use_container_width=True, height=480)

    # Detail expander for selected record
    st.markdown('<div class="section-header">Record Detail</div>', unsafe_allow_html=True)
    record_ids = df_f["record_id"].tolist()
    sel_id = st.selectbox("Select a Record ID to inspect:", record_ids, key="explorer_record")
    if sel_id:
        row = df_f[df_f["record_id"] == sel_id].iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Quality Label", row["quality_label"])
        c2.metric("Predicted Label", row["predicted_label"])
        c3.metric("Quality Score", f"{row['quality_score']:.2f}")
        st.markdown(f"**Prompt:**\n\n{row['prompt']}")
        st.markdown(f"**Response:**\n\n{row['response']}")
        meta_c1, meta_c2, meta_c3 = st.columns(3)
        meta_c1.info(f"Domain: **{row['domain']}**")
        meta_c2.info(f"Complexity: **{row['complexity']}**")
        meta_c3.info(f"Cluster ID: **{row['cluster_id']}**")


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — FLAGGED RESPONSES
# ════════════════════════════════════════════════════════════════════════════

with tab3:
    st.markdown('<div class="section-header">Flagged Responses</div>', unsafe_allow_html=True)
    st.caption("Records labelled **incorrect** or **needs_review** — sorted by quality score (worst first)")

    df_flagged = df_f[df_f["flagged"]].copy().sort_values("quality_score", ascending=True)
    st.metric("Flagged Records", f"{len(df_flagged):,}", f"{len(df_flagged)/max(len(df_f),1)*100:.1f}% of filtered set")

    flag_cols = ["record_id", "domain", "complexity", "quality_label", "quality_score",
                 "predicted_label", "cluster_id"]
    if "prompt_type" in df_flagged.columns:
        flag_cols.insert(3, "prompt_type")

    flag_display = df_flagged[flag_cols].copy()
    flag_display["response_snippet"] = df_flagged["response"].str[:120] + "…"

    def color_flag(val):
        if val == "incorrect":    return "background-color:#3a1a1a; color:#f87171"
        if val == "needs_review": return "background-color:#3a2a1a; color:#fbbf24"
        return ""

    styled_flag = flag_display.style.applymap(color_flag, subset=["quality_label"])
    st.dataframe(styled_flag, use_container_width=True, height=440)

    # Export CSV
    csv_bytes = df_flagged[flag_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️  Download Flagged Records as CSV",
        data=csv_bytes,
        file_name="flagged_responses.csv",
        mime="text/csv",
    )


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — CLUSTER EXPLORER
# ════════════════════════════════════════════════════════════════════════════

with tab4:
    st.markdown('<div class="section-header">Cluster Explorer</div>', unsafe_allow_html=True)

    color_by = st.radio(
        "Color points by:",
        ["quality_label", "cluster_id"],
        horizontal=True,
        key="cluster_color_by",
    )

    proj = st.radio("Projection:", ["t-SNE", "UMAP"], horizontal=True, key="projection")
    x_col = "tsne_x" if proj == "t-SNE" else "umap_x"
    y_col = "tsne_y" if proj == "t-SNE" else "umap_y"

    plot_df = df_f.copy()
    plot_df["prompt_snippet"] = df_f["prompt"].str[:60] + "…"

    if color_by == "quality_label":
        color_map = LABEL_COLORS
        color_col = "quality_label"
        cat_order = {"quality_label": LABEL_ORDER}
    else:
        unique_clusters = sorted(plot_df["cluster_id"].unique())
        cluster_palette = ["#8b5cf6","#f97316","#06b6d4","#ec4899","#10b981","#f59e0b","#6366f1","#84cc16","#ef4444"]
        color_map = {c: cluster_palette[i % len(cluster_palette)] for i, c in enumerate(unique_clusters)}
        color_col = "cluster_id"
        cat_order = {}
        plot_df["cluster_id"] = plot_df["cluster_id"].astype(str)
        color_map = {str(k): v for k, v in color_map.items()}

    fig_scatter = px.scatter(
        plot_df, x=x_col, y=y_col,
        color=color_col,
        color_discrete_map=color_map,
        hover_data={"record_id": True, "prompt_snippet": True, "quality_label": True,
                    x_col: False, y_col: False},
        opacity=0.75,
        template="plotly_dark",
        title=f"{proj} — Coloured by {color_by.replace('_',' ').title()}",
        category_orders=cat_order,
    )
    fig_scatter.update_traces(marker=dict(size=5, line=dict(width=0)))
    fig_scatter.update_layout(height=560, margin=dict(t=40, b=10), legend_title=color_by.replace("_"," ").title())
    st.plotly_chart(fig_scatter, use_container_width=True)

    # Cluster composition table
    st.markdown('<div class="section-header">Cluster Composition</div>', unsafe_allow_html=True)
    comp = df_f.groupby(["cluster_id","quality_label"]).size().unstack(fill_value=0)
    comp["total"] = comp.sum(axis=1)
    for lbl in LABEL_ORDER:
        if lbl in comp.columns:
            comp[f"{lbl}_%"] = (comp[lbl] / comp["total"] * 100).round(1)
    st.dataframe(comp, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 — FAILURE ANALYSIS
# ════════════════════════════════════════════════════════════════════════════

with tab5:
    st.markdown('<div class="section-header">Failure Analysis</div>', unsafe_allow_html=True)

    # Misclassification: predicted vs actual
    df_f["misclassified"] = df_f["quality_label"] != df_f["predicted_label"]

    # ── Heatmap: error rate by domain × complexity ───────────────────────
    st.markdown("#### Misclassification Rate by Domain × Complexity")
    heatmap_data = (
        df_f.groupby(["domain","complexity"])["misclassified"]
        .mean()
        .mul(100)
        .round(1)
        .reset_index()
        .pivot(index="domain", columns="complexity", values="misclassified")
        .reindex(columns=["low","medium","high"])
    )
    fig_heat = px.imshow(
        heatmap_data,
        text_auto=True,
        color_continuous_scale="RdYlGn_r",
        template="plotly_dark",
        labels={"color": "Error Rate (%)"},
        aspect="auto",
        zmin=0, zmax=70,
    )
    fig_heat.update_layout(height=280, margin=dict(t=10, b=10))
    st.plotly_chart(fig_heat, use_container_width=True)

    col_l, col_r = st.columns(2)

    # ── Top prompt_types with most incorrect responses ────────────────────
    with col_l:
        st.markdown("#### Incorrect Responses by Domain")
        inc_domain = (
            df_f[df_f["quality_label"] == "incorrect"]
            .groupby("domain").size()
            .sort_values(ascending=True)
            .reset_index(name="count")
        )
        fig_domain_err = px.bar(
            inc_domain, x="count", y="domain",
            orientation="h", template="plotly_dark",
            color_discrete_sequence=["#f87171"],
            labels={"count": "Incorrect Count", "domain": "Domain"},
        )
        fig_domain_err.update_layout(height=260, margin=dict(t=10,b=10), showlegend=False)
        st.plotly_chart(fig_domain_err, use_container_width=True)

    # ── Most common words in incorrect responses ──────────────────────────
    with col_r:
        st.markdown("#### Most Common Words in Incorrect Responses")
        STOPWORDS = {
            "the","a","an","is","in","of","to","and","for","it","be","as",
            "at","by","we","or","on","are","was","with","this","that","from",
            "have","has","they","but","not","which","its","will","can","more",
            "than","there","their","also","been","one","two","three","when",
            "all","if","would","could","should","may","might","most","about",
        }
        incorrect_texts = " ".join(df_f[df_f["quality_label"] == "incorrect"]["response"].dropna())
        words = re.findall(r"\b[a-z]{4,}\b", incorrect_texts.lower())
        word_freq = Counter(w for w in words if w not in STOPWORDS).most_common(20)
        wf_df = pd.DataFrame(word_freq, columns=["word","count"])
        fig_words = px.bar(
            wf_df.sort_values("count"), x="count", y="word",
            orientation="h", template="plotly_dark",
            color_discrete_sequence=["#8b5cf6"],
            labels={"count":"Frequency","word":"Word"},
        )
        fig_words.update_layout(height=380, margin=dict(t=10,b=10), showlegend=False)
        st.plotly_chart(fig_words, use_container_width=True)

    # ── Confusion pairs ──────────────────────────────────────────────────
    st.markdown("#### Top Prediction Confusion Pairs")
    conf_pairs = (
        df_f[df_f["misclassified"]]
        .groupby(["quality_label","predicted_label"]).size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(10)
    )
    conf_pairs["pair"] = conf_pairs["quality_label"] + " → " + conf_pairs["predicted_label"]
    fig_conf = px.bar(
        conf_pairs.sort_values("count"), x="count", y="pair",
        orientation="h", template="plotly_dark",
        color_discrete_sequence=["#f59e0b"],
        labels={"count":"Count","pair":"True → Predicted"},
    )
    fig_conf.update_layout(height=340, margin=dict(t=10,b=10), showlegend=False)
    st.plotly_chart(fig_conf, use_container_width=True)

    # ── Summary stats ────────────────────────────────────────────────────
    st.markdown("#### Summary")
    total_mis = df_f["misclassified"].sum()
    st.info(
        f"**{total_mis}** of **{len(df_f)}** records misclassified "
        f"({total_mis/max(len(df_f),1)*100:.1f}%)  |  "
        f"Best model: **SVM (RBF)**  |  Test F1: **0.6217**  |  AUC: **0.8403**"
    )
