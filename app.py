
import io
import re
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import streamlit as st

import pdfplumber
from PIL import Image

import easyocr
from sentence_transformers import SentenceTransformer, util
from rapidfuzz import fuzz

# =========================
# Streamlit Page Setup
# =========================
st.set_page_config(page_title="Smart Question Analyzer", page_icon="📘", layout="wide")

# Custom CSS styling
st.markdown(
    """
    <style>
        .main {background-color: #f9fafc;}
        h1, h2, h3, h4 {font-family: 'Segoe UI', sans-serif; color: #2C3E50;}
        .stButton>button {background-color: #3498db; color:white; border-radius:10px; padding:8px 20px;}
        .stTabs [role="tab"] {padding:10px 20px; border-radius:8px;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📘 Smart Question Analyzer")
st.caption("Upload your question papers and discover repeated questions instantly!")

# =========================
# Sidebar Controls
# =========================
with st.sidebar:
    st.image("logo.png", width=80)
    st.header("⚙️ Settings")
    sim_threshold = st.slider(
        "Semantic similarity threshold",
        min_value=0.60,
        max_value=0.95,
        value=0.80,
        step=0.01,
        help="Raise this to make grouping stricter; lower to merge more variations."
    )
    fuzzy_gate = st.slider(
        "Fuzzy gate (pre-check)",
        min_value=50,
        max_value=100,
        value=80,
        step=1,
    )
    min_len = st.number_input("Minimum question length (chars)", 5, 300, 12, 1)

# =========================
# Model (cached)
# =========================
@st.cache_resource(show_spinner=True)
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# =========================
# EasyOCR (cached)
# =========================
@st.cache_resource
def load_ocr():
    return easyocr.Reader(["en"], gpu=False)

ocr_reader = load_ocr()

# =========================
# Helpers — Extraction & Cleaning
# =========================
QUESTION_STARTERS = (
    "what", "why", "how", "explain", "define", "describe", "state", "list",
    "write", "differentiate", "discuss", "prove", "show", "compute", "derive",
    "when", "where", "who", "which", "compare", "contrast", "justify", "illustrate",
)

NUMBERING_SPLIT_RE = re.compile(r"(?:^|\n)\s*\d+\s*[).:-]\s*", flags=re.IGNORECASE)
INLINE_QMARK_RE = re.compile(r"\?\s*$")
WHITESPACE_RE = re.compile(r"\s+")
PAGENO_RE = re.compile(r"^\s*page\s*\d+\s*$", flags=re.IGNORECASE)

def _normalize_space(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()

def looks_like_question(line: str, min_chars: int) -> bool:
    if len(line) < min_chars:
        return False
    s = line.strip()
    if INLINE_QMARK_RE.search(s):
        return True
    low = s.lower()
    for kw in QUESTION_STARTERS:
        if low.startswith(kw + " ") or low == kw:
            return True
    if low.split(" ")[0] in {"prove", "show", "compute", "derive", "evaluate", "solve", "find"}:
        return True
    if PAGENO_RE.match(s):
        return False
    return False

def extract_text_from_pdf(file) -> str:
    text = []
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            t = page.extract_text() or ""
            if t:
                text.append(t)
    return "\n".join(text)

def extract_text_from_image(file) -> str:
    try:
        img = Image.open(file).convert("RGB")
    except Exception:
        img = Image.open(io.BytesIO(file.read())).convert("RGB")
    img_np = np.array(img)
    results = ocr_reader.readtext(img_np, detail=0)
    return "\n".join(results)

def extract_questions_from_text(text: str, min_chars: int) -> List[str]:
    chunks = [c.strip() for c in NUMBERING_SPLIT_RE.split(text) if c and c.strip()]
    if not chunks:
        chunks = [ln.strip() for ln in text.splitlines() if ln.strip()]

    questions: List[str] = []
    for c in chunks:
        c = _normalize_space(c)
        parts = re.split(r"(?<=\?)\s+|\n+", c)
        for p in parts:
            p = _normalize_space(p)
            if looks_like_question(p, min_chars=min_chars):
                questions.append(p)
    return questions

def normalize_for_exact(q: str) -> str:
    q = q.lower()
    q = re.sub(r"[^a-z0-9\s]", "", q)
    q = WHITESPACE_RE.sub(" ", q).strip()
    return q

# =========================
# Grouping Logic
# =========================
def group_questions_semantic(rows: List[Dict], sim_thr: float, fuzzy_gate_score: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not rows:
        return pd.DataFrame(), pd.DataFrame()

    df = pd.DataFrame(rows)
    df["norm"] = df["question"].apply(normalize_for_exact)
    exact_groups = df.groupby("norm")
    exact_rep_map = {k: v.iloc[0]["question"] for k, v in exact_groups}
    unique_df = exact_groups.first().reset_index()

    texts = unique_df["question"].tolist()
    if len(texts) == 1:
        unique_df["cluster_id"] = 0
        df = df.merge(unique_df[["norm", "cluster_id"]], on="norm", how="left")
        clusters = (
            df.groupby("cluster_id")
            .agg(frequency=("question", "count"), representative=("question", lambda s: s.iloc[0]))
            .reset_index().sort_values(["frequency"], ascending=False)
        )
        return clusters, df

    emb = model.encode(texts, convert_to_tensor=True, show_progress_bar=False)
    n = len(texts)
    assigned = np.full(n, -1, dtype=int)
    cluster_id = 0

    for i in range(n):
        if assigned[i] != -1:
            continue
        assigned[i] = cluster_id
        for j in range(i + 1, n):
            if assigned[j] != -1:
                continue
            if fuzz.token_sort_ratio(texts[i], texts[j]) < fuzzy_gate_score:
                continue
            sim = util.cos_sim(emb[i], emb[j]).item()
            if sim >= sim_thr:
                assigned[j] = cluster_id
        cluster_id += 1

    unique_df["cluster_id"] = assigned
    df = df.merge(unique_df[["norm", "cluster_id"]], on="norm", how="left")

    clusters = (
        df.groupby("cluster_id")
        .agg(frequency=("question", "count"), representative=("question", lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]))
        .reset_index().sort_values(["frequency"], ascending=False)
    )

    return clusters, df

# =========================
# Tabs Workflow
# =========================
tab1, tab2, tab3 = st.tabs(["📤 Upload", "📊 Analysis", "📥 Export"])

with tab1:
    st.header("📤 Upload Question Papers")
    uploads = st.file_uploader(
        "Upload one or more PDFs or images (PNG, JPG)",
        type=["pdf", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )

    if uploads:
        st.success(f"{len(uploads)} file(s) uploaded successfully!")

        all_rows: List[Dict] = []
        for file in uploads:
            name = getattr(file, "name", "uploaded")
            suffix = (name.split(".")[-1] or "").lower()

            try:
                if suffix == "pdf" or file.type == "application/pdf":
                    text = extract_text_from_pdf(file)
                else:
                    text = extract_text_from_image(file)
            except Exception as e:
                st.warning(f"Could not extract text from {name}: {e}")
                continue

            questions = extract_questions_from_text(text, min_chars=int(min_len))

            for idx, q in enumerate(questions, start=1):
                all_rows.append({"question": q, "source_file": name, "source_index": idx})

        st.session_state["rows"] = all_rows

with tab2:
    st.header("📊 Analysis Results")
    rows = st.session_state.get("rows", [])

    if not rows:
        st.info("Upload files in the 📤 Upload tab first.")
    else:
        with st.spinner("Clustering similar questions…"):
            clusters_df, expanded_df = group_questions_semantic(rows, sim_thr=float(sim_threshold), fuzzy_gate_score=int(fuzzy_gate))

        if clusters_df.empty:
            st.info("No repeated questions found.")
        else:
            st.subheader("📌 Summary Table")
            st.dataframe(clusters_df[["cluster_id", "frequency", "representative"]], use_container_width=True)

            st.subheader("🔁 Most Repeated Questions")
            top_repeats = clusters_df[clusters_df["frequency"] > 1].sort_values("frequency", ascending=False)
            if not top_repeats.empty:
                st.table(top_repeats[["representative", "frequency"]].head(10))
            else:
                st.write("No repeated questions found.")

            st.subheader("🔍 Cluster Details")
            for _, row in clusters_df.iterrows():
                cid = row["cluster_id"]
                freq = int(row["frequency"])
                rep = row["representative"]
                with st.expander(f"Cluster #{cid} — {freq} occurrence(s)"):
                    sub = expanded_df[expanded_df["cluster_id"] == cid].copy()
                    sub = sub.sort_values(["source_file", "source_index"]).reset_index(drop=True)
                    st.dataframe(sub[["question", "source_file", "source_index"]], use_container_width=True)

with tab3:
    st.header("📥 Export Results")
    rows = st.session_state.get("rows", [])
    if not rows:
        st.info("No data available. Upload and analyze first.")
    else:
        clusters_df, expanded_df = group_questions_semantic(rows, sim_thr=float(sim_threshold), fuzzy_gate_score=int(fuzzy_gate))
        sum_csv = clusters_df.to_csv(index=False).encode("utf-8")
        full_csv = expanded_df.to_csv(index=False).encode("utf-8")

        st.download_button("⬇️ Download Summary CSV", sum_csv, "question_clusters_summary.csv", "text/csv")
        st.download_button("⬇️ Download Full Results CSV", full_csv, "question_clusters_full.csv", "text/csv")

        st.success("Export ready!")

