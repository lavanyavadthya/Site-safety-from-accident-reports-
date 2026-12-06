import json
import re
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

st.set_page_config(page_title="Site Safety Intelligence", page_icon="🦺", layout="wide")

CAUSE_TERMS = {
    "fall from height": ["fell from", "fall from", "fell off", "roof", "scaffold", "ladder", "elevated"],
    "struck by object": ["struck by", "hit by", "falling object", "suspended load"],
    "caught in/between": ["caught between", "caught in", "pinned", "crushed between", "entangled"],
    "electrocution": ["electrocut", "electric shock", "energized", "power line", "electrical contact"],
    "same-level slip/trip": ["slipped", "slip", "tripped", "trip", "same level"],
}
ACTIVITY_TERMS = {
    "roofing": ["roof", "roofing"], "scaffolding": ["scaffold", "scaffolding"],
    "excavation": ["excavat", "trench", "trenching"],
    "material handling": ["material handling", "carried", "lifting material", "unloading"],
    "concrete / formwork": ["concrete", "formwork", "shuttering", "rebar", "pouring"],
    "electrical work": ["electrical", "wiring", "circuit", "power connection"],
    "equipment operation": ["forklift", "crane", "excavator", "vehicle", "truck", "loader"],
}
EQUIPMENT_TERMS = {
    "ladder": ["ladder"], "scaffold": ["scaffold"], "crane / hoist": ["crane", "hoist", "rigging"],
    "vehicle": ["truck", "vehicle", "forklift", "loader"],
    "power tool": ["saw", "drill", "grinder", "power tool"],
    "electrical panel": ["electrical panel", "switchboard", "breaker"],
    "excavator": ["excavator", "backhoe"],
}
CONTROL_TERMS = {
    "guardrail / fall arrest": ["guardrail", "guard rail", "fall arrest", "harness", "lifeline"],
    "exclusion zone / spotter": ["exclusion zone", "barricade", "spotter", "signal person"],
    "machine guarding": ["machine guard", "guarding"],
    "lockout-tagout": ["lockout", "tagout", "loto", "de-energized"],
    "trench protection": ["trench box", "shoring", "sloping", "benching"],
    "housekeeping": ["housekeeping", "debris", "clutter", "slippery"],
    "PPE": ["hard hat", "safety glasses", "gloves", "personal protective"],
    "training / supervision": ["training", "supervisor", "instructed", "competent person"],
}

def clean_text(value):
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).replace("\x00", " ")).strip()

def find_term(text, mapping, default):
    low = text.lower()
    for label, terms in mapping.items():
        if any(term in low for term in terms):
            return label
    return default

def extract_fields(text):
    text = clean_text(text)
    cause = find_term(text, CAUSE_TERMS, "other / unclear")
    return {
        "cause": cause,
        "activity": find_term(text, ACTIVITY_TERMS, "not stated / unclear"),
        "equipment": find_term(text, EQUIPMENT_TERMS, "not stated / unclear"),
        "missing_control": find_term(text, CONTROL_TERMS, "not stated / unclear"),
        "evidence_quote": text[:350],
        "confidence": "medium" if cause != "other / unclear" else "low",
    }

def ollama_extract(text, model, base_url):
    import requests
    prompt = f"""Extract fields from this construction accident narrative. Do not infer unsupported facts.
Return ONLY valid JSON with keys cause, activity, equipment, missing_control, evidence_quote, confidence.
Use "other / unclear" or "not stated / unclear" when evidence is absent.
Cause must be one of: fall from height; struck by object; caught in/between; electrocution; same-level slip/trip; other / unclear.
Narrative: {text[:5000]}"""
    response = requests.post(
        f"{base_url.rstrip('/')}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False, "format": "json"},
        timeout=180,
    )
    response.raise_for_status()
    return json.loads(response.json().get("response", "{}"))

def build_index(texts):
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=50000)
    return vectorizer, vectorizer.fit_transform(texts)

def recommend_controls(query):
    q = query.lower()
    controls = []
    if any(x in q for x in ["height", "roof", "scaffold", "ladder", "elevated"]):
        controls.append("Verify an inspected working platform, guardrails and suitable fall protection.")
    if any(x in q for x in ["crane", "lifting", "hoist", "suspended"]):
        controls.extend([
            "Establish a lifting exclusion zone with a competent lifting supervisor and signaler.",
            "Keep workers clear of suspended loads and confirm communication before lifting.",
        ])
    if any(x in q for x in ["trench", "excavat"]):
        controls.append("Verify required trench protection and safe access/egress before entry.")
    if any(x in q for x in ["electrical", "power", "wiring", "panel"]):
        controls.append("Verify isolation, lockout-tagout and absence of hazardous energy before work.")
    if any(x in q for x in ["vehicle", "forklift", "traffic", "equipment"]):
        controls.append("Separate pedestrians and mobile plant; confirm a spotter and traffic route where needed.")
    if not controls:
        controls.append("Review retrieved evidence with a competent safety professional and confirm task-specific controls.")
    controls.append("These are review prompts, not a substitute for the site risk assessment or permit-to-work.")
    return controls

st.title("🦺 Site Safety Intelligence")
st.caption("Turn accident narratives into traceable, activity-specific pre-task safety prompts.")
st.warning("Decision-support prototype only. A competent safety professional must verify every warning and complete the formal risk assessment.")

with st.sidebar:
    st.header("Load accident data")
    uploaded = st.file_uploader("Upload OSHA accident data (CSV)", type=["csv"])
    st.caption("Use the permitted dataset/version. Keep the panel's 150 test records isolated until final evaluation.")
    use_ollama = st.checkbox("Use local Ollama extraction (optional)")
    ollama_model = st.text_input("Ollama model", "qwen2.5:7b")
    ollama_url = st.text_input("Ollama URL", "http://localhost:11434")

if uploaded is None:
    st.info("Upload a CSV containing accident narratives. A stable report/record ID is strongly recommended.")
    st.markdown("Preserve original narratives and IDs. Remove blank/duplicate records. Do not expose held-out coded labels during development.")
    st.stop()

try:
    df = pd.read_csv(uploaded, low_memory=False)
except Exception as exc:
    st.error(f"Could not read CSV: {exc}")
    st.stop()
if df.empty:
    st.error("The uploaded CSV contains no records.")
    st.stop()

cols = list(df.columns)
def guess_col(keys):
    return next((c for c in cols if any(k in str(c).lower() for k in keys)), cols[0])

st.header("1. Select dataset fields")
a, b, c = st.columns(3)
with a:
    id_col = st.selectbox("Record ID column", ["(use row number)"] + cols)
with b:
    guess = guess_col(["narrative", "abstract", "description", "event", "text"])
    text_col = st.selectbox("Narrative column", cols, index=cols.index(guess))
with c:
    outcome_guess = next((c for c in cols if any(k in str(c).lower() for k in ["degree", "severity", "injury", "outcome"])), None)
    outcome_options = ["(not available)"] + cols
    outcome_col = st.selectbox("Coded outcome column (optional)", outcome_options,
                               index=outcome_options.index(outcome_guess) if outcome_guess else 0)

work = df.copy()
work["_record_id"] = work[id_col].astype(str) if id_col != "(use row number)" else work.index.astype(str)
work["_narrative"] = work[text_col].map(clean_text)
initial_count = len(work)
work = work[work["_narrative"].str.len() > 0].drop_duplicates(subset=["_record_id"]).reset_index(drop=True)
st.write(f"Loaded **{initial_count:,}** rows; retained **{len(work):,}** non-empty, unique records.")
if len(work) < 2:
    st.error("At least two non-empty unique narratives are required.")
    st.stop()

st.header("2. Structured extraction")
if st.button("Extract fields for all loaded records", type="primary"):
    rows = []
    progress = st.progress(0)
    for i, row in work.iterrows():
        try:
            fields = ollama_extract(row["_narrative"], ollama_model, ollama_url) if use_ollama else extract_fields(row["_narrative"])
        except Exception:
            fields = extract_fields(row["_narrative"])
            fields["confidence"] = "fallback (local LLM unavailable)"
        rows.append({"record_id": row["_record_id"], **fields})
        progress.progress((i + 1) / len(work))
    st.session_state["extracted"] = pd.DataFrame(rows)
    st.session_state["work"] = work
    st.success("Extraction completed. Review evidence and uncertainty before use.")

if "extracted" in st.session_state:
    extracted = st.session_state["extracted"]
    st.dataframe(extracted, use_container_width=True, height=300)
    st.download_button("Download extracted records (CSV)", extracted.to_csv(index=False).encode("utf-8"),
                       "site_safety_extractions.csv", "text/csv")

    st.header("3. Pre-task warning: retrieve top 3 similar reports")
    query = st.text_area("Planned work description",
                         placeholder="Shuttering for a bridge pier at 8 m height with a crane working nearby.")
    if st.button("Generate pre-task warning") and query.strip():
        indexed = st.session_state["work"].copy()
        vec, matrix = build_index(indexed["_narrative"].tolist())
        scores = cosine_similarity(vec.transform([query]), matrix).ravel()
        top_indices = scores.argsort()[::-1][:min(3, len(scores))]
        top = indexed.iloc[top_indices].copy()
        top["similarity"] = scores[top_indices]
        top = top.merge(extracted, left_on="_record_id", right_on="record_id", how="left")
        st.subheader("Watch for")
        causes = top["cause"].dropna().unique().tolist()
        st.write(", ".join(causes) if causes else "Review retrieved accident narratives.")
        st.subheader("Top matching accident records")
        for _, row in top.iterrows():
            st.markdown(f"**Record ID: {row['_record_id']}** · Similarity: {row['similarity']:.3f}")
            narrative = row["_narrative"]
            st.write(narrative[:600] + ("…" if len(narrative) > 600 else ""))
            st.caption(f"Cause: {row.get('cause', 'not available')} | Activity: {row.get('activity', 'not available')}")
        st.subheader("Controls to verify")
        for item in recommend_controls(query):
            st.markdown(f"- {item}")
        st.caption("Similarity is not proof of causation. Confirm controls against site conditions and approved procedures.")

    st.header("4. Descriptive severity analysis")
    if outcome_col != "(not available)":
        outcomes = work[["_record_id"]].copy()
        outcomes["outcome"] = work[outcome_col].astype(str).values
        joined = outcomes.merge(extracted[["record_id", "activity", "cause"]],
                                left_on="_record_id", right_on="record_id", how="left")
        joined["severe"] = joined["outcome"].str.contains(r"fatal|hospital|inpatient", case=False, na=False)
        summary = joined.groupby(["activity", "cause"], dropna=False).agg(
            severe_records=("severe", "sum"), total_reported_records=("severe", "size")
        ).reset_index()
        summary["reported_severe_share"] = (
            summary["severe_records"] / summary["total_reported_records"]
        ).round(3)
        st.dataframe(summary.sort_values("severe_records", ascending=False), use_container_width=True)
        st.caption("These are proportions among reported records, not injury probabilities.")
    else:
        st.info("Select an outcome column to show optional fatality/hospitalisation descriptive analysis.")

st.header("5. TF-IDF + Logistic Regression baseline")
st.caption("Upload a separate human-labelled development CSV with columns named narrative and cause. Never train on the held-out 150.")
labels_file = st.file_uploader("Human-labelled development CSV", type=["csv"], key="labels")
if labels_file is not None:
    try:
        lab = pd.read_csv(labels_file)
        if not {"narrative", "cause"}.issubset(lab.columns):
            st.error("The labelled CSV must contain columns named narrative and cause.")
        elif lab["cause"].nunique() < 2 or len(lab) < 10:
            st.error("Provide at least 10 reviewed examples across at least two cause classes.")
        else:
            x_train, x_val, y_train, y_val = train_test_split(
                lab["narrative"].fillna("").astype(str), lab["cause"].astype(str),
                test_size=0.2, random_state=42, stratify=lab["cause"]
            )
            model = Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=50000)),
                ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ])
            model.fit(x_train, y_train)
            pred = model.predict(x_val)
            st.metric("Development validation accuracy", f"{accuracy_score(y_val, pred):.3f}")
            st.text(classification_report(y_val, pred, zero_division=0))
            st.caption("These are development validation metrics, not final held-out test results.")

st.divider()
st.caption("Record dataset version, download date, file names, cleaning log, software/model versions, prompts, random seeds and hardware.")
