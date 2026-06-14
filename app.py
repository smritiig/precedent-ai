import streamlit as st
import chromadb
import numpy as np
from openai import OpenAI
from rank_bm25 import BM25Okapi
import pandas as pd
import json
import os

st.set_page_config(page_title="Precedent AI", page_icon="⚖️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700;900&family=Source+Sans+Pro:wght@300;400;600;700&display=swap');

.stApp {
    background: linear-gradient(180deg, #0a0f1a 0%, #111827 50%, #0a0f1a 100%);
}

.main-title {
    font-family: 'Playfair Display', serif;
    font-size: 3rem;
    font-weight: 900;
    background: linear-gradient(135deg, #c9a84c, #f0d078, #c9a84c);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: 1px;
    margin-bottom: 0;
}

.sub-title {
    font-family: 'Source Sans Pro', sans-serif;
    font-size: 1.1rem;
    color: #8b9dc3;
    font-weight: 300;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 0;
}

.team-badge {
    font-family: 'Source Sans Pro', sans-serif;
    font-size: 0.85rem;
    color: #c9a84c;
    letter-spacing: 1px;
    padding: 5px 15px;
    border: 1px solid rgba(201, 168, 76, 0.2);
    border-radius: 20px;
    display: inline-block;
    margin-top: 5px;
}

.section-header {
    font-family: 'Playfair Display', serif;
    font-size: 1.6rem;
    color: #c9a84c;
    border-bottom: 2px solid rgba(201, 168, 76, 0.2);
    padding-bottom: 8px;
    margin-top: 20px;
}

.case-card {
    background: linear-gradient(145deg, #1a2332, #1e293b);
    border: 1px solid rgba(201, 168, 76, 0.13);
    border-left: 4px solid #c9a84c;
    border-radius: 8px;
    padding: 20px;
    margin: 15px 0;
}

.case-name {
    font-family: 'Playfair Display', serif;
    font-size: 1.2rem;
    color: #f0d078;
    margin-bottom: 5px;
}

.case-meta {
    font-family: 'Source Sans Pro', sans-serif;
    font-size: 0.9rem;
    color: #8b9dc3;
}

.case-summary {
    font-family: 'Source Sans Pro', sans-serif;
    font-size: 0.95rem;
    color: #d1d5db;
    background: #0d1117;
    border-radius: 6px;
    padding: 12px 15px;
    margin-top: 10px;
    border-left: 3px solid rgba(201, 168, 76, 0.33);
    line-height: 1.6;
}

.outcome-badge {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 15px;
    font-size: 0.8rem;
    font-weight: 600;
    font-family: 'Source Sans Pro', sans-serif;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}

.outcome-affirmed { background: #064e3b; color: #6ee7b7; }
.outcome-reversed { background: #7f1d1d; color: #fca5a5; }
.outcome-dismissed { background: #78350f; color: #fcd34d; }
.outcome-remanded { background: #1e3a5f; color: #93c5fd; }
.outcome-unknown { background: #374151; color: #9ca3af; }

.analysis-box {
    background: linear-gradient(145deg, #1a2332, #1e293b);
    border: 1px solid rgba(201, 168, 76, 0.13);
    border-radius: 10px;
    padding: 25px;
    margin: 15px 0;
}

.token-info {
    font-family: 'Source Sans Pro', sans-serif;
    font-size: 0.8rem;
    color: #4b5563;
    text-align: right;
    margin-top: 10px;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111827, #0a0f1a) !important;
    border-right: 1px solid rgba(201, 168, 76, 0.13);
}

.stTextArea textarea {
    background: #1a2332 !important;
    border: 1px solid rgba(201, 168, 76, 0.2) !important;
    color: #d1d5db !important;
    font-family: 'Source Sans Pro', sans-serif !important;
    border-radius: 8px !important;
}

.stButton > button {
    background: linear-gradient(135deg, #c9a84c, #a07c2a) !important;
    color: #0a0f1a !important;
    font-family: 'Source Sans Pro', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: 1px !important;
    text-transform: uppercase !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 12px !important;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #f0d078, #c9a84c) !important;
}

div[data-testid="stExpander"] {
    background: linear-gradient(145deg, #1a2332, #1e293b) !important;
    border: 1px solid rgba(201, 168, 76, 0.13) !important;
    border-left: 4px solid #c9a84c !important;
    border-radius: 8px !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}

.stTabs [data-baseweb="tab"] {
    background: #1a2332 !important;
    border-radius: 8px 8px 0 0 !important;
    color: #8b9dc3 !important;
    font-family: 'Source Sans Pro', sans-serif !important;
    font-weight: 600 !important;
}

.stTabs [aria-selected="true"] {
    background: #c9a84c !important;
    color: #0a0f1a !important;
}
</style>
""", unsafe_allow_html=True)

# Header
col_icon, col_title = st.columns([0.08, 0.92])
with col_icon:
    st.markdown('<p style="font-size:3rem; margin-top:10px;">&#9878;</p>', unsafe_allow_html=True)
with col_title:
    st.markdown('<p class="main-title">Precedent AI</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Retrieval-Augmented Legal Case Discovery &amp; Analysis</p>', unsafe_allow_html=True)

st.markdown('<span class="team-badge">Team Token Titans &#8212; Ayush &middot; Smriti &middot; Suhana</span>', unsafe_allow_html=True)
st.divider()

# Load indexes
@st.cache_resource
def load_indexes():
    df = pd.read_csv(os.getenv("CHUNKS_CSV_PATH", "data/precedent_ai_chunks_embedded.csv"))
    chunks = df["chunk_text"].tolist()
    ids = df["chunk_id"].tolist()

    meta_cols = [c for c in df.columns if c not in ["chunk_id", "chunk_text", "embedding"]]
    metadatas = []
    for _, row in df.iterrows():
        meta = {}
        for col in meta_cols:
            val = row[col]
            if pd.isna(val):
                meta[col] = ""
            elif col in ["year", "citation_count", "chunk_index", "total_chunks"]:
                meta[col] = int(val)
            else:
                meta[col] = str(val)
        metadatas.append(meta)

    cl = chromadb.Client()
    col = cl.create_collection(name="cases", metadata={"hnsw:space": "cosine"})
    for i in range(0, len(df), 500):
        batch = df.iloc[i:i+500]
        col.add(
            ids=batch["chunk_id"].tolist(),
            documents=batch["chunk_text"].tolist(),
            embeddings=[json.loads(e) for e in batch["embedding"].tolist()],
            metadatas=metadatas[i:i+500],
        )

    tokenized = [c.lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized)
    return col, chunks, ids, metadatas, bm25

with st.spinner("Loading case law database (~2 min first time)..."):
    collection, all_chunks, all_ids, all_metadatas, bm25_index = load_indexes()

# Sidebar
with st.sidebar:
    st.markdown('<p style="font-family: Playfair Display, serif; font-size: 1.3rem; color: #c9a84c;">&#9881; Configuration</p>', unsafe_allow_html=True)
    api_key = st.text_input("OpenAI API Key", type="password")
    n_results = st.slider("Cases to retrieve", 3, 15, 8)
    sem_weight = st.slider("Semantic weight", 0.0, 1.0, 0.6, 0.1)
    kw_weight = 1.0 - sem_weight

    st.divider()
    st.markdown('<p style="font-family: Playfair Display, serif; font-size: 1.3rem; color: #c9a84c;">&#128269; Filters</p>', unsafe_allow_html=True)
    subcategory = st.selectbox("Legal Domain", [
        "All Categories", "wage_and_hour", "discrimination",
        "collective_bargaining", "wrongful_termination", "leave_and_benefits"
    ])
    min_year = st.slider("Minimum year", 2000, 2024, 2000)

    st.divider()
    db_count = collection.count()
    st.markdown(f'<div style="background: #0d1117; border-radius: 8px; padding: 12px; border: 1px solid rgba(201,168,76,0.13);"><p style="font-size: 0.75rem; color: #6b7280; margin: 0;">DATABASE</p><p style="font-size: 1.1rem; color: #c9a84c; margin: 2px 0; font-weight: 700;">{db_count:,} chunks</p><p style="font-size: 0.75rem; color: #6b7280; margin: 5px 0 0 0;">SEARCH MODE</p><p style="font-size: 0.85rem; color: #8b9dc3; margin: 2px 0;">{sem_weight:.0%} Semantic + {kw_weight:.0%} BM25</p></div>', unsafe_allow_html=True)


# Hybrid search helper
def do_hybrid_search(query_text, oc, n, where_filter, sw, kw):
    qe = oc.embeddings.create(model="text-embedding-3-small", input=query_text).data[0].embedding

    sk = {"query_embeddings": [qe], "n_results": min(n * 3, 50)}
    if where_filter:
        sk["where"] = where_filter
    sr = collection.query(**sk)

    ss = {}
    sd = {}
    for i in range(len(sr["ids"][0])):
        cid = sr["ids"][0][i]
        ss[cid] = 1 - sr["distances"][0][i]
        sd[cid] = {"text": sr["documents"][0][i], "meta": sr["metadatas"][0][i]}

    qt = query_text.lower().split()
    br = bm25_index.get_scores(qt)
    bm = br.max() if br.max() > 0 else 1
    bn = br / bm
    bt = np.argsort(br)[::-1][:n * 3]

    bs = {}
    for idx in bt:
        cid = all_ids[idx]
        bs[cid] = float(bn[idx])
        if cid not in sd:
            sd[cid] = {"text": all_chunks[idx], "meta": all_metadatas[idx]}

    ac = set(ss.keys()) | set(bs.keys())
    sx = max(ss.values()) if ss else 1
    sn_val = min(ss.values()) if ss else 0

    combined = []
    for cid in ac:
        s = ss.get(cid, 0)
        b = bs.get(cid, 0)
        sno = (s - sn_val) / (sx - sn_val) if sx > sn_val else s
        h = sw * sno + kw * b
        combined.append({"text": sd[cid]["text"], "meta": sd[cid]["meta"],
                         "sim": s, "bm25": b, "hybrid": h})

    combined.sort(key=lambda x: x["hybrid"], reverse=True)

    seen = set()
    unique = []
    for r in combined:
        ci = r["meta"].get("cluster_id", "")
        if ci not in seen:
            seen.add(ci)
            unique.append(r)
    return unique[:n]


# TABS
tab1, tab2, tab3 = st.tabs(["Case Research", "Decision Prediction", "Evaluation"])

# ================================================================
# TAB 1: CASE RESEARCH
# ================================================================
with tab1:
    query = st.text_area(
        "Describe your legal situation:",
        placeholder="e.g., My client, a 55-year-old manager, was terminated and replaced by a 32-year-old with less experience...",
        height=120,
        key="research_query"
    )

    if st.button("SEARCH PRECEDENTS", type="primary", use_container_width=True, key="search_btn"):
        if not api_key:
            st.error("Please enter your OpenAI API key in the sidebar.")
        elif not query:
            st.error("Please describe your legal situation.")
        else:
            with st.spinner("Searching case law database..."):
                oc = OpenAI(api_key=api_key)

                where_filter = None
                fl = []
                if subcategory != "All Categories":
                    fl.append({"subcategory": subcategory})
                if min_year > 2000:
                    fl.append({"year": {"$gte": min_year}})
                if len(fl) == 1:
                    where_filter = fl[0]
                elif len(fl) > 1:
                    where_filter = {"$and": fl}

                unique = do_hybrid_search(query, oc, n_results, where_filter, sem_weight, kw_weight)

                ctx = ""
                for i, r in enumerate(unique):
                    m = r["meta"]
                    ctx += "--- CASE " + str(i+1) + " ---\n"
                    ctx += "Case: " + str(m.get("case_name", "Unknown")) + "\n"
                    ctx += "Court: " + str(m.get("court_name", "Unknown")) + "\n"
                    ctx += "Year: " + str(m.get("year", "Unknown")) + "\n"
                    ctx += "Outcome: " + str(m.get("primary_outcome", "Unknown")) + "\n"
                    ctx += "\nExcerpt:\n" + r["text"] + "\n\n"

                sys_prompt = (
                    "You are Precedent AI, a labor law research assistant. "
                    "ONLY use the court opinions provided.\n\n"
                    "For each relevant case, format EXACTLY like this:\n\n"
                    "**Case: [case name]**\n"
                    "- **Court:** [court name]\n"
                    "- **Year:** [year]\n"
                    "- **Outcome:** [outcome]\n"
                    "- **Relevance:** [2-3 sentence explanation of why this case is relevant]\n\n"
                    "After listing all cases, add:\n\n"
                    "**Practical Takeaway:**\n"
                    "[2-3 sentence summary of what these precedents mean for the attorney]\n\n"
                    "IMPORTANT: Use the EXACT same format for every single case. Do not vary the structure."
                )

                resp = oc.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "system", "content": sys_prompt},
                              {"role": "user", "content": "QUESTION:\n" + query + "\n\nCASES:\n" + ctx}],
                    temperature=0.3, max_tokens=2000,
                )
                answer = resp.choices[0].message.content

                summaries = {}
                for r in unique:
                    m = r["meta"]
                    case_name = str(m.get("case_name", "Unknown"))
                    try:
                        sum_resp = oc.chat.completions.create(
                            model="gpt-4o-mini",
                            messages=[{"role": "user",
                                       "content": "Summarize this court opinion excerpt in 2-3 sentences. Include the key legal issue and the court's ruling.\n\nCase: " + case_name + "\nCourt: " + str(m.get("court_name","")) + "\nYear: " + str(m.get("year","")) + "\n\nExcerpt:\n" + r["text"][:3000]}],
                            temperature=0.2, max_tokens=150,
                        )
                        summaries[case_name] = sum_resp.choices[0].message.content
                    except:
                        summaries[case_name] = "Summary unavailable."

            st.divider()
            st.markdown('<p class="section-header">Legal Analysis</p>', unsafe_allow_html=True)
            st.markdown(answer)

            st.divider()
            st.markdown('<p class="section-header">Retrieved Precedents (' + str(len(unique)) + ' cases)</p>', unsafe_allow_html=True)

            for i, r in enumerate(unique):
                m = r["meta"]
                case_name = str(m.get("case_name", "Unknown"))
                court = str(m.get("court_name", ""))
                year = str(m.get("year", ""))
                outcome = str(m.get("primary_outcome", "unknown"))
                subcat = str(m.get("subcategory", ""))
                summary = summaries.get(case_name, "Summary unavailable.")

                outcome_class = "outcome-" + outcome if outcome in ["affirmed","reversed","dismissed","remanded"] else "outcome-unknown"

                card_html = '<div class="case-card">'
                card_html += '<div class="case-name">Case ' + str(i+1) + ': ' + case_name + '</div>'
                card_html += '<div class="case-meta">' + court + ' &middot; ' + year + ' &middot; <span class="outcome-badge ' + outcome_class + '">' + outcome + '</span> &middot; ' + subcat + '</div>'
                card_html += '<div class="case-summary"><strong>Summary:</strong> ' + summary + '</div>'
                card_html += '</div>'
                st.markdown(card_html, unsafe_allow_html=True)

                with st.expander("View scores and opinion excerpt - " + case_name[:50]):
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Hybrid", f"{r['hybrid']:.3f}")
                    c2.metric("Semantic", f"{r['sim']:.3f}")
                    c3.metric("BM25", f"{r['bm25']:.3f}")
                    c4.metric("Citations", str(m.get("citation_count", "0")))
                    st.text(r["text"][:2000] + "...")

            st.divider()
            usage = resp.usage
            st.markdown('<div class="token-info">Tokens: ' + str(usage.total_tokens) + ' | Model: GPT-4o-mini | Search: ' + f"{sem_weight:.0%}" + ' semantic + ' + f"{kw_weight:.0%}" + ' BM25</div>', unsafe_allow_html=True)

    elif not query:
        st.markdown('<div style="text-align: center; padding: 60px 20px; color: #6b7280;"><p style="font-size: 3rem; margin-bottom: 10px;">&#9878;</p><p style="font-family: Playfair Display, serif; font-size: 1.5rem; color: #8b9dc3;">Enter your legal situation above to search 1,200+ labor law precedents</p><p style="font-size: 0.9rem; color: #4b5563; margin-top: 15px;">Powered by hybrid search (semantic + keyword) and GPT-4o-mini analysis</p></div>', unsafe_allow_html=True)


# ================================================================
# TAB 2: DECISION PREDICTION
# ================================================================
with tab2:
    st.markdown('<p class="section-header">Decision Prediction: With vs Without RAG</p>', unsafe_allow_html=True)
    st.caption("Tests whether providing retrieved precedents improves the LLM's ability to predict case outcomes (Professor Feedback #2)")

    case_facts = st.text_area(
        "Enter case facts to predict outcome:",
        placeholder="e.g., A 55-year-old employee with 20 years of excellent performance reviews was terminated. She was replaced by a 30-year-old male with 3 years of experience...",
        height=150,
        key="predict_query"
    )

    if st.button("PREDICT OUTCOME", type="primary", use_container_width=True, key="predict_btn"):
        if not api_key:
            st.error("Enter your OpenAI API key in the sidebar.")
        elif not case_facts:
            st.error("Enter case facts above.")
        else:
            oc = OpenAI(api_key=api_key)

            col_no_rag, col_with_rag = st.columns(2)

            with col_no_rag:
                with st.spinner("Predicting without RAG..."):
                    no_rag_prompt = "You are a legal analyst. Based ONLY on the case facts below, predict the most likely outcome.\n\nChoose ONE: affirmed, reversed, remanded, dismissed, plaintiff_wins, defendant_wins\n\nCase facts:\n" + case_facts[:2000] + '\n\nRespond with ONLY a JSON object:\n{"predicted_outcome": "...", "confidence": "high/medium/low", "reasoning": "one sentence"}'

                    try:
                        resp_no = oc.chat.completions.create(
                            model="gpt-4o-mini",
                            messages=[{"role": "user", "content": no_rag_prompt}],
                            temperature=0.1, max_tokens=200,
                        )
                        raw_no = resp_no.choices[0].message.content.strip().replace("```json","").replace("```","").strip()
                        pred_no = json.loads(raw_no)
                    except:
                        pred_no = {"predicted_outcome": "error", "confidence": "none", "reasoning": "Failed to parse"}

                st.markdown("### Without RAG")
                st.metric("Predicted Outcome", pred_no.get("predicted_outcome", "unknown").upper())
                st.metric("Confidence", pred_no.get("confidence", "unknown").upper())
                st.info("**Reasoning:** " + pred_no.get("reasoning", "N/A"))

            with col_with_rag:
                with st.spinner("Retrieving precedents + predicting..."):
                    qe = oc.embeddings.create(model="text-embedding-3-small", input=case_facts[:500]).data[0].embedding
                    sr = collection.query(query_embeddings=[qe], n_results=5)

                    precedent_text = ""
                    for i in range(len(sr["ids"][0])):
                        m = sr["metadatas"][0][i]
                        precedent_text += "- " + str(m.get("case_name","Unknown")) + " (" + str(m.get("court_name","")) + ", " + str(m.get("year","")) + "): Outcome: " + str(m.get("primary_outcome","unknown")) + ". Category: " + str(m.get("subcategory","")) + "\n"

                    rag_prompt = "You are a legal analyst. Based on the case facts AND the similar precedent cases provided, predict the most likely outcome.\n\nChoose ONE: affirmed, reversed, remanded, dismissed, plaintiff_wins, defendant_wins\n\nCase facts:\n" + case_facts[:2000] + "\n\nSimilar precedent cases:\n" + precedent_text + '\n\nRespond with ONLY a JSON object:\n{"predicted_outcome": "...", "confidence": "high/medium/low", "reasoning": "one sentence"}'

                    try:
                        resp_rag = oc.chat.completions.create(
                            model="gpt-4o-mini",
                            messages=[{"role": "user", "content": rag_prompt}],
                            temperature=0.1, max_tokens=200,
                        )
                        raw_rag = resp_rag.choices[0].message.content.strip().replace("```json","").replace("```","").strip()
                        pred_rag = json.loads(raw_rag)
                    except:
                        pred_rag = {"predicted_outcome": "error", "confidence": "none", "reasoning": "Failed to parse"}

                st.markdown("### With RAG")
                st.metric("Predicted Outcome", pred_rag.get("predicted_outcome", "unknown").upper())
                st.metric("Confidence", pred_rag.get("confidence", "unknown").upper())
                st.success("**Reasoning:** " + pred_rag.get("reasoning", "N/A"))

            st.divider()
            st.markdown('<p class="section-header">Precedents Used for RAG Prediction</p>', unsafe_allow_html=True)
            for line in precedent_text.strip().split("\n"):
                if line.strip():
                    st.markdown(line)


# ================================================================
# TAB 3: EVALUATION (LLM-as-Judge)
# ================================================================
with tab3:
    st.markdown('<p class="section-header">Summarization Quality — LLM-as-Judge</p>', unsafe_allow_html=True)
    st.caption("Generates a case summary and evaluates it on Accuracy, Completeness, and Faithfulness (1-5) — Addresses RQ2")

    eval_text = st.text_area(
        "Paste a court opinion excerpt to evaluate:",
        placeholder="Paste the first 3000-5000 characters of any court opinion from your dataset...",
        height=200,
        key="eval_query"
    )

    if st.button("GENERATE AND EVALUATE SUMMARY", type="primary", use_container_width=True, key="eval_btn"):
        if not api_key:
            st.error("Enter your OpenAI API key in the sidebar.")
        elif not eval_text:
            st.error("Paste a court opinion excerpt above.")
        else:
            oc = OpenAI(api_key=api_key)

            with st.spinner("Generating summary..."):
                try:
                    sum_resp = oc.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[{"role": "user",
                                   "content": "Summarize this court opinion in 3-4 sentences. Include the key facts, legal issue, and the court's ruling.\n\nOpinion:\n" + eval_text[:6000]}],
                        temperature=0.3, max_tokens=300,
                    )
                    summary = sum_resp.choices[0].message.content
                except:
                    summary = "Error generating summary."

            st.markdown('<p class="section-header">Generated Summary</p>', unsafe_allow_html=True)
            st.markdown('<div class="case-summary">' + summary + '</div>', unsafe_allow_html=True)

            with st.spinner("Evaluating quality with LLM-as-Judge..."):
                try:
                    judge_prompt = 'Rate this summary of a court opinion on three criteria (1-5 each):\n\n1. ACCURACY: Does the summary correctly state the outcome?\n2. COMPLETENESS: Does it cover the key facts, legal issue, and ruling?\n3. FAITHFULNESS: Is everything in the summary supported by the original?\n\nOriginal opinion (first 3000 chars):\n' + eval_text[:3000] + '\n\nGenerated summary:\n' + summary + '\n\nRespond with ONLY JSON: {"accuracy": X, "completeness": X, "faithfulness": X, "explanation": "brief explanation"}'

                    judge_resp = oc.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[{"role": "user", "content": judge_prompt}],
                        temperature=0.1, max_tokens=200,
                    )
                    raw_judge = judge_resp.choices[0].message.content.strip().replace("```json","").replace("```","").strip()
                    scores = json.loads(raw_judge)
                except:
                    scores = {"accuracy": 0, "completeness": 0, "faithfulness": 0, "explanation": "Evaluation failed"}

            st.divider()
            st.markdown('<p class="section-header">Quality Scores</p>', unsafe_allow_html=True)

            c1, c2, c3, c4 = st.columns(4)
            acc = scores.get("accuracy", 0)
            comp = scores.get("completeness", 0)
            faith = scores.get("faithfulness", 0)
            avg = (acc + comp + faith) / 3

            c1.metric("Accuracy", str(acc) + "/5")
            c2.metric("Completeness", str(comp) + "/5")
            c3.metric("Faithfulness", str(faith) + "/5")
            c4.metric("Overall", f"{avg:.1f}/5")

            if scores.get("explanation"):
                st.info("**Judge Explanation:** " + scores["explanation"])
