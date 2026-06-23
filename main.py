"""
app.py  –  Nemotron Task-Type Classifier  |  Streamlit App (Redesigned UI)
"""

import re
import string
import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Nemotron Classifier",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Design system ─────────────────────────────────────────────────────────────
PALETTE = {
    "ink": "#0F0F1A",
    "slate": "#1C1C2E",
    "panel": "#242438",
    "rim": "#2E2E48",
    "muted": "#6B6B8A",
    "silver": "#A0A0B8",
    "snow": "#F0F0F8",
    "violet": "#7C6FF7",
    "indigo": "#4F46E5",
    "teal": "#0CC8B0",
    "amber": "#F59E0B",
    "rose": "#F43F5E",
    "green": "#10B981",
}

LABEL_COLORS = {
    "textual cipher and string transformation tasks": "#7C6FF7",
    "unit and measurement transformation tasks": "#F59E0B",
    "bitwise and binary transformation tasks": "#0CC8B0",
    "physics-based quantitative reasoning tasks": "#F43F5E",
    "numerical representation conversion tasks": "#3B82F6",
    "symbolic and algebraic manipulation tasks": "#A855F7",
    "UNKNOWN_NEEDS_RECLASSIFY": "#6B6B8A",
}

LABEL_ICONS = {
    "textual cipher and string transformation tasks": "🔤",
    "unit and measurement transformation tasks": "📐",
    "bitwise and binary transformation tasks": "⬡",
    "physics-based quantitative reasoning tasks": "⚛️",
    "numerical representation conversion tasks": "🔢",
    "symbolic and algebraic manipulation tasks": "∑",
    "UNKNOWN_NEEDS_RECLASSIFY": "❓",
}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
    color: {PALETTE['snow']};
}}
.stApp {{ background: {PALETTE['ink']}; }}

/* ── Sidebar ── */
[data-testid="stSidebar"] {{
    background: {PALETTE['slate']} !important;
    border-right: 1px solid {PALETTE['rim']};
}}
[data-testid="stSidebar"] * {{ color: {PALETTE['silver']} !important; }}
[data-testid="stSidebar"] .stRadio label {{ color: {PALETTE['snow']} !important; font-weight:500; }}
[data-testid="stSidebar"] .stTextInput input {{
    background: {PALETTE['panel']}; border-color: {PALETTE['rim']};
    color: {PALETTE['snow']} !important; border-radius: 8px;
}}

/* ── Nav pill ── */
.nav-pill {{
    display:inline-block; padding:4px 12px; border-radius:20px;
    background:{PALETTE['panel']}; border:1px solid {PALETTE['rim']};
    font-size:0.75rem; font-weight:600; letter-spacing:.06em;
    text-transform:uppercase; color:{PALETTE['violet']}; margin-bottom:18px;
}}

/* ── Page title ── */
.page-title {{
    font-size:2rem; font-weight:700; letter-spacing:-.02em;
    color:{PALETTE['snow']}; margin-bottom:2px;
}}
.page-sub {{
    font-size:.9rem; color:{PALETTE['muted']}; margin-bottom:0;
    font-weight:400;
}}

/* ── KPI card ── */
.kpi-wrap {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:20px 0; }}
.kpi {{
    background:{PALETTE['panel']}; border:1px solid {PALETTE['rim']};
    border-radius:12px; padding:18px 20px; position:relative; overflow:hidden;
}}
.kpi::before {{
    content:''; position:absolute; top:0; left:0; right:0; height:3px;
    background:linear-gradient(90deg,{PALETTE['violet']},{PALETTE['teal']});
}}
.kpi-label {{ font-size:.7rem; font-weight:600; letter-spacing:.08em;
              text-transform:uppercase; color:{PALETTE['muted']}; margin-bottom:6px; }}
.kpi-value {{ font-size:1.8rem; font-weight:700; color:{PALETTE['snow']};
              font-family:'JetBrains Mono',monospace; line-height:1; }}
.kpi-delta {{ font-size:.75rem; color:{PALETTE['teal']}; margin-top:4px; }}

/* ── Prediction box ── */
.pred-card {{
    background:{PALETTE['panel']}; border:1px solid {PALETTE['rim']};
    border-radius:16px; padding:28px; margin:16px 0; position:relative; overflow:hidden;
}}
.pred-accent {{
    position:absolute; top:0; left:0; width:5px; height:100%;
}}
.pred-icon {{ font-size:2rem; margin-bottom:10px; }}
.pred-label-tag {{
    font-size:.65rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase;
    color:{PALETTE['muted']}; margin-bottom:8px;
}}
.pred-label-text {{ font-size:1.15rem; font-weight:600; color:{PALETTE['snow']}; line-height:1.3; }}
.pred-conf {{
    font-family:'JetBrains Mono',monospace; font-size:2.4rem;
    font-weight:700; color:{PALETTE['violet']}; margin-top:14px;
}}
.pred-conf-label {{ font-size:.75rem; color:{PALETTE['muted']}; margin-top:2px; }}

/* ── Confidence bar ── */
.cbar-wrap {{ margin:6px 0 12px; }}
.cbar-label {{ display:flex; justify-content:space-between; margin-bottom:4px;
               font-size:.78rem; color:{PALETTE['silver']}; }}
.cbar-track {{ background:{PALETTE['rim']}; border-radius:6px; height:8px; overflow:hidden; }}
.cbar-fill {{ height:100%; border-radius:6px; transition:width .5s ease; }}

/* ── Section title ── */
.section-title {{
    font-size:.7rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase;
    color:{PALETTE['muted']}; margin:28px 0 14px; padding-bottom:8px;
    border-bottom:1px solid {PALETTE['rim']};
}}

/* ── Table ── */
[data-testid="stDataFrame"] {{
    border:1px solid {PALETTE['rim']}; border-radius:10px; overflow:hidden;
}}
[data-testid="stDataFrame"] th {{
    background:{PALETTE['panel']} !important; color:{PALETTE['silver']} !important;
    font-size:.7rem !important; letter-spacing:.06em; text-transform:uppercase;
}}
[data-testid="stDataFrame"] td {{ color:{PALETTE['snow']} !important; }}

/* ── Inputs ── */
.stTextArea textarea {{
    background:{PALETTE['panel']} !important; border:1px solid {PALETTE['rim']} !important;
    color:{PALETTE['snow']} !important; border-radius:10px !important;
    font-family:'Inter',sans-serif; font-size:.9rem;
}}
.stTextArea textarea:focus {{ border-color:{PALETTE['violet']} !important; box-shadow:none !important; }}
.stTextArea label {{ color:{PALETTE['silver']} !important; font-size:.8rem !important;
                     font-weight:600; letter-spacing:.05em; text-transform:uppercase; }}

/* ── Primary button ── */
.stButton > button[kind="primary"] {{
    background:linear-gradient(135deg,{PALETTE['indigo']},{PALETTE['violet']});
    border:none; border-radius:10px; color:white; font-weight:600;
    font-size:.95rem; padding:12px; letter-spacing:.01em;
    transition:opacity .2s;
}}
.stButton > button[kind="primary"]:hover {{ opacity:.88; }}

/* ── File uploader ── */
[data-testid="stFileUploader"] {{
    background:{PALETTE['panel']}; border:1.5px dashed {PALETTE['rim']};
    border-radius:12px; padding:16px;
}}
[data-testid="stFileUploader"] label {{ color:{PALETTE['silver']} !important; }}

/* ── Divider ── */
hr {{ border-color:{PALETTE['rim']} !important; margin:24px 0 !important; }}

/* ── Metric override ── */
[data-testid="metric-container"] {{
    background:{PALETTE['panel']}; border:1px solid {PALETTE['rim']};
    border-radius:12px; padding:14px 18px;
}}
[data-testid="metric-container"] label {{ color:{PALETTE['muted']} !important; font-size:.72rem !important;
                                          text-transform:uppercase; letter-spacing:.07em; }}
[data-testid="metric-container"] [data-testid="stMetricValue"] {{
    color:{PALETTE['snow']} !important; font-family:'JetBrains Mono',monospace;
}}

/* ── Slider ── */
.stSlider [data-testid="stTickBar"] {{ color:{PALETTE['muted']}; }}

/* ── Warning / error / success ── */
.stAlert {{ border-radius:10px; border:none; }}

/* ── Radio ── */
[data-testid="stRadio"] label span {{ font-size:.88rem !important; }}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_data
def load_data(path):
    return pd.read_csv(path)


@st.cache_resource
def load_model():
    model = joblib.load("nemotron_model.pkl")
    tfidf = joblib.load("tfidf_vectorizer.pkl")
    le = joblib.load("label_encoder.pkl")
    return model, tfidf, le


def clean_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"[%s]" % re.escape(string.punctuation), "", text)
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"\d", "", text)
    return text.strip()


def chart_layout(fig, height=400):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color=PALETTE["silver"], size=12),
        margin=dict(l=10, r=10, t=40, b=10),
        title_font=dict(size=13, color=PALETTE["silver"], family="Inter"),
        showlegend=False,
    )
    fig.update_xaxes(gridcolor=PALETTE["rim"], zerolinecolor=PALETTE["rim"],
                     tickfont=dict(size=11))
    fig.update_yaxes(gridcolor=PALETTE["rim"], zerolinecolor=PALETTE["rim"],
                     tickfont=dict(size=11))
    return fig


def conf_bars_html(proba_df, top_n=6):
    rows = proba_df.head(top_n).itertuples()
    html = '<div style="margin-top:8px;">'
    for r in rows:
        color = LABEL_COLORS.get(r._1, PALETTE["violet"])
        icon = LABEL_ICONS.get(r._1, "•")
        pct = r._2
        html += f"""
        <div class="cbar-wrap">
            <div class="cbar-label">
                <span>{icon} {r._1}</span>
                <span style="font-family:'JetBrains Mono',monospace;font-weight:600;
                      color:{color};">{pct:.1f}%</span>
            </div>
            <div class="cbar-track">
                <div class="cbar-fill" style="width:{pct}%;background:{color};"></div>
            </div>
        </div>"""
    html += "</div>"
    return html


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style="padding:8px 0 20px;">
      <div style="font-size:1.6rem;">⬡</div>
      <div style="font-size:1.1rem;font-weight:700;color:{PALETTE['snow']};margin-top:4px;">
        Nemotron</div>
      <div style="font-size:.75rem;color:{PALETTE['muted']};letter-spacing:.05em;">
        TASK CLASSIFIER</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["📊 Dataset", "📈 Visualisations", "🤖 Predict"],
        label_visibility="collapsed",
    )

    st.markdown(f"<div style='margin:24px 0 8px;font-size:.65rem;font-weight:700;"
                f"letter-spacing:.1em;text-transform:uppercase;color:{PALETTE['muted']};'>"
                f"DATA SOURCE</div>", unsafe_allow_html=True)
    csv_path = st.text_input("CSV path", value="final_Nemotron_training_data.csv",
                             label_visibility="collapsed")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style="font-size:.72rem;color:{PALETTE['muted']};line-height:1.6;">
      TF-IDF · Random Forest<br>
      6 task categories · 9,500 samples<br><br>
      <span style="color:{PALETTE['violet']};">⬡</span> Built with Streamlit
    </div>
    """, unsafe_allow_html=True)

# ── Load data ─────────────────────────────────────────────────────────────────
data_loaded = os.path.exists(csv_path)
df = load_data(csv_path) if data_loaded else None
if not data_loaded and page != "🤖 Predict":
    st.warning(f"Dataset not found at `{csv_path}`. Add a valid path in the sidebar.")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 – DATASET
# ═══════════════════════════════════════════════════════════════════════════════
if page == "📊 Dataset":
    st.markdown('<div class="nav-pill">Dataset Explorer</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Training Data</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Inspect the raw dataset powering the classifier.</div>',
        unsafe_allow_html=True)

    if df is None:
        st.info("Provide a valid CSV path in the sidebar to explore the dataset.")
        st.stop()

    # KPI cards
    st.markdown(f"""
    <div class="kpi-wrap">
      <div class="kpi">
        <div class="kpi-label">Total Records</div>
        <div class="kpi-value">{len(df):,}</div>
        <div class="kpi-delta">↑ Full dataset</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Columns</div>
        <div class="kpi-value">{len(df.columns)}</div>
        <div class="kpi-delta">All features</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Unique Labels</div>
        <div class="kpi-value">{df["label"].nunique()}</div>
        <div class="kpi-delta">Task categories</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Missing Values</div>
        <div class="kpi-value">{int(df.isnull().sum().sum())}</div>
        <div class="kpi-delta" style="color:{'#10B981' if df.isnull().sum().sum() == 0 else '#F43F5E'};">
          {'✓ Clean' if df.isnull().sum().sum() == 0 else '⚠ Needs review'}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Schema</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        info_df = pd.DataFrame({
            "Column": df.columns,
            "Dtype": df.dtypes.astype(str).values,
            "Non-Null": df.notnull().sum().values,
            "Nulls": df.isnull().sum().values,
        })
        st.dataframe(info_df, use_container_width=True, hide_index=True)
    with col2:
        text_stats = pd.DataFrame({
            "Column": ["prompt", "generated_cot"],
            "Avg chars": [df["prompt"].str.len().mean().round(1),
                          df["generated_cot"].str.len().mean().round(1)],
            "Max chars": [df["prompt"].str.len().max(),
                          df["generated_cot"].str.len().max()],
            "Min chars": [df["prompt"].str.len().min(),
                          df["generated_cot"].str.len().min()],
        })
        st.dataframe(text_stats, use_container_width=True, hide_index=True)

    st.markdown('<div class="section-title">Sample Records</div>', unsafe_allow_html=True)
    n = st.slider("Rows to display", 5, 50, 10)
    st.dataframe(df.head(n), use_container_width=True)

    st.markdown('<div class="section-title">Label Distribution</div>', unsafe_allow_html=True)
    lc = df["label"].value_counts().reset_index()
    lc.columns = ["label", "count"]
    lc["pct"] = (lc["count"] / len(df) * 100).round(2)
    st.dataframe(lc, use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 – VISUALISATIONS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Visualisations":
    st.markdown('<div class="nav-pill">Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Data Visualisations</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Distribution and length analysis across all task categories.</div>',
        unsafe_allow_html=True)

    if df is None:
        st.info("Provide a valid CSV path in the sidebar.")
        st.stop()

    lc = df["label"].value_counts().reset_index()
    lc.columns = ["label", "count"]

    st.markdown('<div class="section-title">Task Category Distribution</div>',
                unsafe_allow_html=True)
    fig1 = px.bar(lc, x="count", y="label", orientation="h",
                  color="label", color_discrete_map=LABEL_COLORS, text="count",
                  labels={"count": "Samples", "label": ""})
    fig1.update_traces(textposition="outside", textfont=dict(size=11, color=PALETTE["silver"]),
                       marker_line_width=0)
    chart_layout(fig1, 380)
    fig1.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig1, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-title">Label Share</div>', unsafe_allow_html=True)
        fig2 = px.pie(lc, values="count", names="label",
                      color="label", color_discrete_map=LABEL_COLORS, hole=0.55)
        fig2.update_traces(textposition="inside", textinfo="percent",
                           textfont=dict(size=11), marker=dict(line=dict(color=PALETTE["ink"], width=2)))
        chart_layout(fig2, 360)
        fig2.update_layout(
            annotations=[dict(text="Labels", x=0.5, y=0.5, font_size=13,
                              font_color=PALETTE["silver"], showarrow=False)])
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        st.markdown('<div class="section-title">Prompt Length</div>', unsafe_allow_html=True)
        df["prompt_len"] = df["prompt"].str.len()
        fig3 = px.histogram(df, x="prompt_len", nbins=60,
                            color_discrete_sequence=[PALETTE["violet"]],
                            labels={"prompt_len": "Character count"})
        fig3.update_traces(marker_line_width=0, opacity=0.85)
        chart_layout(fig3, 360)
        st.plotly_chart(fig3, use_container_width=True)

    st.markdown('<div class="section-title">Prompt Length by Category</div>',
                unsafe_allow_html=True)
    df["prompt_len"] = df["prompt"].str.len()
    fig4 = px.box(df, x="label", y="prompt_len", color="label",
                  color_discrete_map=LABEL_COLORS,
                  labels={"label": "", "prompt_len": "Character count"})
    fig4.update_traces(marker_size=3, line_width=1.5)
    chart_layout(fig4, 420)
    fig4.update_layout(xaxis_tickangle=-20)
    st.plotly_chart(fig4, use_container_width=True)

    st.markdown('<div class="section-title">Chain-of-Thought Length by Category</div>',
                unsafe_allow_html=True)
    df["cot_len"] = df["generated_cot"].str.len()
    fig5 = px.violin(df, x="label", y="cot_len", color="label",
                     color_discrete_map=LABEL_COLORS, box=True,
                     labels={"label": "", "cot_len": "CoT character count"})
    chart_layout(fig5, 420)
    fig5.update_layout(xaxis_tickangle=-20)
    st.plotly_chart(fig5, use_container_width=True)

    st.markdown('<div class="section-title">Missing Values</div>', unsafe_allow_html=True)
    missing = df.isnull().sum().reset_index()
    missing.columns = ["column", "missing"]
    fig6 = px.bar(missing, x="column", y="missing",
                  color="missing", color_continuous_scale=[[0, PALETTE["teal"]], [1, PALETTE["rose"]]],
                  labels={"missing": "Missing count", "column": "Column"})
    fig6.update_traces(marker_line_width=0)
    chart_layout(fig6, 300)
    st.plotly_chart(fig6, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 – PREDICT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Predict":
    st.markdown('<div class="nav-pill">Inference</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Classify a Prompt</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Enter a prompt — with or without chain-of-thought — '
        'to identify its reasoning task category.</div>', unsafe_allow_html=True)

    model_ready = all(os.path.exists(f)
                      for f in ["nemotron_model.pkl", "tfidf_vectorizer.pkl", "label_encoder.pkl"])
    if not model_ready:
        st.error("Model artifacts not found. Run `python train_model.py` first.")
        st.code("python train_model.py", language="bash")
        st.stop()

    model, tfidf, le = load_model()

    st.markdown('<div class="section-title">Input</div>', unsafe_allow_html=True)
    col_in1, col_in2 = st.columns(2)
    with col_in1:
        user_prompt = st.text_area("Prompt", height=160,
                                   placeholder="In Alice's Wonderland, a secret bit manipulation …")
    with col_in2:
        user_cot = st.text_area("Chain-of-Thought (optional)", height=160,
                                placeholder="The task is to deduce a rule …")

    predict_btn = st.button("⬡  Classify Task", type="primary", use_container_width=True)

    if predict_btn:
        combined = (user_prompt + " " + user_cot).strip()
        if not combined:
            st.warning("Enter at least a prompt to classify.")
        else:
            cleaned = clean_text(combined)
            vec = tfidf.transform([cleaned])
            pred_idx = model.predict(vec)[0]
            pred_prob = model.predict_proba(vec)[0]
            label = le.inverse_transform([pred_idx])[0]
            confidence = pred_prob[pred_idx] * 100
            color = LABEL_COLORS.get(label, PALETTE["violet"])
            icon = LABEL_ICONS.get(label, "⬡")

            st.markdown('<div class="section-title">Result</div>', unsafe_allow_html=True)
            c1, c2 = st.columns([3, 2])
            with c1:
                st.markdown(f"""
                <div class="pred-card">
                  <div class="pred-accent" style="background:{color};"></div>
                  <div class="pred-icon">{icon}</div>
                  <div class="pred-label-tag">Predicted Category</div>
                  <div class="pred-label-text">{label}</div>
                  <div class="pred-conf">{confidence:.1f}<span style="font-size:1.2rem;
                    color:{PALETTE['muted']};">%</span></div>
                  <div class="pred-conf-label">Confidence Score</div>
                </div>
                """, unsafe_allow_html=True)
            with c2:
                st.metric("Confidence", f"{confidence:.1f}%")
                st.metric("Class Index", pred_idx)

            st.markdown('<div class="section-title">All Class Probabilities</div>',
                        unsafe_allow_html=True)
            proba_df = pd.DataFrame({
                "label": le.classes_,
                "conf": (pred_prob * 100).round(2),
            }).sort_values("conf", ascending=False)

            st.markdown(conf_bars_html(proba_df), unsafe_allow_html=True)

    # ── Batch ─────────────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">Batch Prediction</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:.82rem;color:{PALETTE["muted"]};margin-bottom:12px;">'
                'Upload a CSV with a <code>prompt</code> column (optional: '
                '<code>generated_cot</code>).</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
    if uploaded:
        batch_df = pd.read_csv(uploaded)
        if "prompt" not in batch_df.columns:
            st.error("CSV must contain a `prompt` column.")
        else:
            if "generated_cot" in batch_df.columns:
                batch_df["combined"] = (batch_df["prompt"].astype(str) + " " +
                                        batch_df["generated_cot"].astype(str))
            else:
                batch_df["combined"] = batch_df["prompt"].astype(str)

            batch_df["combined_clean"] = batch_df["combined"].apply(clean_text)
            X_batch = tfidf.transform(batch_df["combined_clean"])
            preds = model.predict(X_batch)
            probas = model.predict_proba(X_batch).max(axis=1) * 100
            batch_df["predicted_label"] = le.inverse_transform(preds)
            batch_df["confidence_%"] = probas.round(2)

            st.success(f"✓ Classified {len(batch_df):,} rows.")
            st.dataframe(batch_df[["prompt", "predicted_label", "confidence_%"]],
                         use_container_width=True)

            st.download_button(
                "⬇  Download Predictions CSV",
                data=batch_df.to_csv(index=False).encode("utf-8"),
                file_name="nemotron_predictions.csv",
                mime="text/csv",
            )


# This is a sample Python script.

# Press Shift+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.


def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    print(f'Hi, {name}')  # Press Ctrl+F8 to toggle the breakpoint.


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    print_hi('PyCharm')

# See PyCharm help at https://www.jetbrains.com/help/pycharm/

