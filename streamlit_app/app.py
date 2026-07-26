import json
import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from groq import Groq
from dotenv import load_dotenv

load_dotenv()  # reads .env in the project root, if present — does nothing if the file is absent

st.set_page_config(page_title="AML Alert Triage Copilot", page_icon=":shield:", layout="wide")

# ---------- minimal, restrained styling — compliance-tool aesthetic, not a marketing page ----------
st.markdown("""
<style>
    .stApp { background-color: #0f1420; }
    section[data-testid="stSidebar"] { background-color: #141a2b; }
    .risk-badge {
        display: inline-block; padding: 6px 14px; border-radius: 4px;
        font-family: 'Courier New', monospace; font-weight: 700; font-size: 1.1rem;
    }
    .narrative-box {
        background-color: #1a2035; border-left: 3px solid #4a7fd6;
        padding: 18px 20px; border-radius: 4px; line-height: 1.6; font-size: 0.95rem;
    }
    .factor-row { font-family: 'Courier New', monospace; font-size: 0.85rem; color: #9aa5c4; }
    h1, h2, h3 { font-family: 'Helvetica Neue', sans-serif; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_demo_data():
    return pd.read_parquet(r"C:\Users\user\Desktop\Projects\aml_project\streamlit_app\demo_accounts.parquet")


@st.cache_resource
def get_groq_client():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        # fallback for platforms (e.g. Streamlit Community Cloud) that expose
        # secrets via st.secrets rather than as environment variables —
        # wrapped in try/except since st.secrets raises if no secrets file exists at all
        try:
            api_key = st.secrets.get("GROQ_API_KEY")
        except Exception:
            api_key = None
    if not api_key:
        st.error(
            "GROQ_API_KEY not found. Create a `.env` file in this folder with "
            "`GROQ_API_KEY=your-key-here` (local), or set it under the app's "
            "Secrets settings (Streamlit Community Cloud)."
        )
        st.stop()
    return Groq(api_key=api_key)


TYPOLOGY_DOCS = {
    "FAN-OUT": "Fan-Out is a layering technique where a single account rapidly distributes funds to many different recipient accounts, breaking a large sum into smaller, less conspicuous amounts.",
    "FAN-IN": "Fan-In is the mirror image of Fan-Out: many different accounts send funds into a single collecting account, often to consolidate small deposits before moving them onward.",
    "CYCLE": "A Cycle pattern occurs when funds move through a chain of accounts and eventually return to the account that originated them, creating the appearance of legitimate activity while money never leaves the network.",
    "GATHER-SCATTER": "Gather-Scatter combines a Fan-In phase (funds gathered into a hub) followed by a Fan-Out phase (funds scattered back out), making the money trail harder to follow than a simple fan pattern.",
    "SCATTER-GATHER": "Scatter-Gather is the reverse sequence: funds are first scattered from one account to many, then gathered back together at a separate downstream account.",
    "STACK": "A Stack pattern involves funds passing sequentially through a chain of intermediary accounts, each hop adding a layer of separation between source and final recipient.",
    "BIPARTITE": "A Bipartite pattern involves two distinct groups of accounts transacting with each other in a many-to-many fashion, without any single dominant hub account.",
    "RANDOM": "Random laundering activity does not follow a clean structural template — transactions appear scattered without a consistent hub, cycle, or clear directional flow.",
}


def risk_color(score):
    if score >= 0.7:
        return "#e05c5c", "HIGH"
    elif score >= 0.3:
        return "#e0a94c", "MEDIUM"
    else:
        return "#5ca878", "LOW"


def generate_narrative(client, account_id, risk_score, top_factors, typology, confidence, typology_def):
    factors_text = "\n".join([f"- {f['feature']}: {f['value']:.4f}" for f in top_factors])

    if typology:
        typology_block = f"""Predicted typology match: {typology} (model confidence: {confidence:.2f})
Typology definition: {typology_def}"""
    else:
        typology_block = "Typology match: not available — this account is not part of a known labeled pattern group, so no structural typology comparison can be made."

    prompt = f"""You are an AML analyst assistant. Draft a short, factual alert narrative for the account below.

STRICT RULES:
- Only use the facts provided below. Do not invent transaction details, dates, or amounts not given here.
- If no typology match is available, state plainly that this is a general risk-score-based flag without a structural pattern classification.
- If a typology IS given, describe it as a structural resemblance, not a certainty.
- Keep it to 3-4 sentences, professional compliance-note style.

FACTS:
Account ID: {account_id}
Model risk score: {risk_score:.4f} (ranking signal from a trained classifier, not a calibrated probability)
{typology_block}
Top contributing factors (SHAP explainability analysis):
{factors_text}

Write the narrative now."""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return response.choices[0].message.content


# ---------- sidebar: account queue ----------
st.sidebar.markdown("## AML Alert Triage Copilot")
st.sidebar.caption("Demo — IBM AML synthetic dataset (HI-Small)")

df = load_demo_data()

sort_choice = st.sidebar.radio("Sort queue by", ["Risk score (high → low)", "Risk score (low → high)"])
df_sorted = df.sort_values("risk_score", ascending=(sort_choice.endswith("low)")))

account_labels = [f"{row.account_id}  —  risk {row.risk_score:.3f}" for row in df_sorted.itertuples()]
selected_label = st.sidebar.radio("Flagged accounts", account_labels, index=0, label_visibility="collapsed")
selected_account_id = selected_label.split("  —  ")[0]

st.sidebar.markdown("---")
st.sidebar.caption(
    "This is a portfolio demo. Risk scores are ranking signals from a trained "
    "classifier, not calibrated probabilities. Ground-truth labels exist only "
    "because this is a labeled research dataset — a real deployment would not "
    "have them at scoring time."
)

# ---------- main panel ----------
row = df[df["account_id"] == selected_account_id].iloc[0]

# parquet round-trips a Python None as NaN (a float), and NaN is truthy in Python —
# without this fix, every "no typology match" account would incorrectly show a typology badge
if pd.isna(row["predicted_typology"]):
    row = row.copy()
    row["predicted_typology"] = None
    row["typology_confidence"] = None

color, label = risk_color(row["risk_score"])

st.markdown(f"# Account `{row['account_id']}`")

col1, col2, col3 = st.columns([1, 1, 2])
with col1:
    st.markdown(f"""<span class="risk-badge" style="background-color:{color}22; color:{color}; border:1px solid {color};">
                {label} RISK — {row['risk_score']:.4f}</span>""", unsafe_allow_html=True)
with col2:
    if row["predicted_typology"]:
        st.markdown(f"""<span class="risk-badge" style="background-color:#4a7fd622; color:#4a7fd6; border:1px solid #4a7fd6;">
                    {row['predicted_typology']} ({row['typology_confidence']:.0%} conf.)</span>""", unsafe_allow_html=True)
    else:
        st.markdown('<span class="factor-row">No typology match — not a labeled pattern-group hub</span>', unsafe_allow_html=True)

st.write("")

left, right = st.columns([1, 1])

with left:
    st.subheader("Top contributing factors")
    st.caption("From SHAP explainability analysis — how much each feature pushed the risk score up or down")

    factors = json.loads(row["top_factors"])
    factor_names = [f["feature"] for f in factors][::-1]
    factor_values = [f["value"] for f in factors][::-1]
    bar_colors = ["#e05c5c" if v > 0 else "#4a7fd6" for v in factor_values]

    fig = go.Figure(go.Bar(
        x=factor_values, y=factor_names, orientation="h",
        marker_color=bar_colors,
    ))
    fig.update_layout(
        height=260, margin=dict(l=0, r=10, t=10, b=10),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c8ceda", size=12),
        xaxis=dict(gridcolor="#2a3145", zerolinecolor="#4a5170"),
    )
    st.plotly_chart(fig, use_container_width=True)

    if row["predicted_typology"]:
        st.subheader(f"Typology: {row['predicted_typology']}")
        st.write(TYPOLOGY_DOCS.get(row["predicted_typology"], ""))

with right:
    st.subheader("Alert narrative")
    st.caption("Generated on demand, grounded only in the model outputs shown on the left")

    if st.button("Generate narrative", type="primary"):
        client = get_groq_client()
        with st.spinner("Drafting narrative..."):
            typology_def = TYPOLOGY_DOCS.get(row["predicted_typology"]) if row["predicted_typology"] else None
            narrative = generate_narrative(
                client, row["account_id"], row["risk_score"], factors,
                row["predicted_typology"], row["typology_confidence"], typology_def,
            )
        st.session_state[f"narrative_{selected_account_id}"] = narrative

    cached = st.session_state.get(f"narrative_{selected_account_id}")
    if cached:
        st.markdown(f'<div class="narrative-box">{cached}</div>', unsafe_allow_html=True)
    else:
        st.info("Click \"Generate narrative\" to draft an alert note for this account.")