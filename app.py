"""
app.py – Streamlit QA interface
DSAI 413 – Assignment 1 – ColPali Multi-Modal RAG
"""

import streamlit as st
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()   # picks up OPENAI_API_KEY from .env if present

from ingestion  import ingest_pdf_folder
from retrieval  import ColPaliRetriever
from generation import generate_answer
from evaluation import run_evaluation_suite

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ColPali RAG – Multi-Modal Document QA",
    page_icon="📄",
    layout="wide",
)

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [
    ("retriever",    None),
    ("chat_history", []),
    ("index_ready",  False),
    ("eval_results", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ── Citation renderer  (defined BEFORE it is referenced below) ────────────────
def _render_citations(citations, show_images, show_chunks, show_tables):
    with st.expander(f"📎 {len(citations)} source page(s)"):
        for i, c in enumerate(citations, 1):
            st.markdown(
                f"**[{i}] {c['doc']} – Page {c['page']}**  "
                f"`score: {c['score']:.4f}`  "
                f"*{c.get('retrieval_method', '')}*"
            )

            cols = st.columns([1, 1, 1])
            cols[0].metric("Tables",  c.get("n_tables", 0))
            cols[1].metric("Figures", c.get("n_figures", 0))
            cols[2].metric("Chunks",  len(c.get("text_chunks", [])))

            if show_images and c.get("image_path") and Path(c["image_path"]).exists():
                st.image(c["image_path"], use_column_width=True)

            if show_tables and c.get("tables_md"):
                st.markdown("**Extracted tables:**")
                for tbl in c["tables_md"][:2]:
                    st.markdown(tbl)

            if show_chunks and c.get("text_chunks"):
                st.markdown("**Text chunks:**")
                for chunk in c["text_chunks"][:2]:
                    st.text(chunk[:400])

            if c.get("figures"):
                caps = [f["caption"] for f in c["figures"] if f.get("caption")]
                if caps:
                    st.markdown("**Figure/chart captions:** " + " | ".join(caps[:3]))

            st.divider()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ ColPali RAG")
    st.caption("DSAI 413 – Assignment 1")
    st.divider()

    st.subheader("Index Management")
    index_dir = st.text_input("Index directory", value="colpali_index")
    pdf_dir   = st.text_input("PDF folder",      value="pdfs")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔨 Build", use_container_width=True,
                     help="Ingest PDFs and build ColPali index"):
            with st.spinner("Building index… (this takes a few minutes)"):
                try:
                    ingest_pdf_folder(pdf_dir, index_dir)
                    st.session_state.retriever   = ColPaliRetriever(index_dir)
                    st.session_state.index_ready = True
                    st.success("Index ready!")
                except Exception as e:
                    st.error(f"{e}")

    with col2:
        if st.button("📂 Load", use_container_width=True,
                     help="Load existing index"):
            if Path(index_dir).exists():
                with st.spinner("Loading index…"):
                    try:
                        st.session_state.retriever   = ColPaliRetriever(index_dir)
                        st.session_state.index_ready = True
                        st.success("Loaded!")
                    except Exception as e:
                        st.error(f"{e}")
            else:
                st.warning("Index not found. Click Build first.")

    # Show FAISS status when index is loaded
    if st.session_state.index_ready and st.session_state.retriever:
        info = st.session_state.retriever.index_info()
        st.divider()
        st.subheader("📊 Index Info")
        st.caption(
            f"{info['n_pages']} pages · dim={info['embedding_dim']}"
        )
        faiss_label = (
            f"✅ Active (threshold={info['faiss_threshold']})"
            if info["faiss_enabled"]
            else f"⏸ Standby (kicks in at >{info['faiss_threshold']} pages)"
        )
        st.caption(f"FAISS: {faiss_label}")

    st.divider()
    st.subheader("Retrieval Settings")
    top_k       = st.slider("Top-k pages", 1, 8, 3)
    show_images = st.toggle("Show page images",     value=True)
    show_chunks = st.toggle("Show text chunks",     value=False)
    show_tables = st.toggle("Show extracted tables", value=True)

    st.divider()
    st.subheader("Evaluation")
    if st.button("🧪 Run Eval Suite", use_container_width=True):
        if st.session_state.index_ready:
            with st.spinner("Running benchmark queries…"):
                st.session_state.eval_results = run_evaluation_suite(
                    st.session_state.retriever
                )
        else:
            st.warning("Load an index first.")

    if st.session_state.eval_results:
        st.caption(f"{len(st.session_state.eval_results)} queries evaluated")
        avg_score = (
            sum(r["top_score"] for r in st.session_state.eval_results)
            / len(st.session_state.eval_results)
        )
        avg_lat = (
            sum(r["latency_ms"] for r in st.session_state.eval_results)
            / len(st.session_state.eval_results)
        )
        st.metric("Avg top-1 score", f"{avg_score:.3f}")
        st.metric("Avg latency",     f"{avg_lat:.0f} ms")

# ── Main panel ────────────────────────────────────────────────────────────────
st.title("📄 ColPali Multi-Modal Document QA")
st.caption(
    "Retrieval powered by **ColPali** (visual page embeddings + MaxSim late interaction). "
    "Handles text, tables, charts, and figures without OCR. "
    "**FAISS IVF-Flat** pre-filtering scales retrieval to large corpora."
)

if not st.session_state.index_ready:
    st.info("👈 Build or load a ColPali index from the sidebar to get started.")

    with st.expander("ℹ️ How this system works"):
        st.markdown("""
**Pipeline:**
1. **Ingest** – Each PDF page is rendered as an image and embedded by ColPali (ColQwen2 / ColSmol).  
   ColPali produces ~1030 patch-level vectors per page, capturing text, tables, charts, and figures visually.
2. **Chunk** – Text is also extracted and split into semantic chunks (2-pass structural + sentence segmentation).  
   Tables are extracted as Markdown. Figure captions are detected via regex.
3. **FAISS Index** – Mean-pooled page vectors are indexed in a FAISS IVF-Flat index.  
   For large corpora (>300 pages) FAISS shortlists candidates before MaxSim re-ranking.
4. **Retrieve** – At query time, the question is embedded by ColPali and scored against  
   pages via **MaxSim** (ColBERT-style late interaction): `score = Σ_q max_d dot(q, d_patch)`.
5. **Generate** – The top-k page images + extracted context are sent to a VLM (GPT-4o-mini or Qwen2-VL)  
   to produce a grounded, citation-backed answer.
        """)
    st.stop()

# ── Chat history ──────────────────────────────────────────────────────────────
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("citations"):
            _render_citations(msg["citations"], show_images, show_chunks, show_tables)

# ── Chat input ────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask a question about the documents…"):
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("🔍 Retrieving relevant pages via ColPali…"):
            hits = st.session_state.retriever.retrieve(prompt, top_k=top_k)

        with st.spinner("🤖 Generating grounded answer…"):
            answer, citations = generate_answer(prompt, hits)

        st.markdown(answer)
        _render_citations(citations, show_images, show_chunks, show_tables)

    st.session_state.chat_history.append({
        "role":      "assistant",
        "content":   answer,
        "citations": citations,
    })

# ── Evaluation results ────────────────────────────────────────────────────────
if st.session_state.eval_results:
    st.divider()
    st.subheader("📊 Evaluation Results")
    import pandas as pd
    df = pd.DataFrame(st.session_state.eval_results)[
        ["query", "modality", "top_doc", "top_page", "top_score", "latency_ms"]
    ]
    df["latency_ms"] = df["latency_ms"].round(0).astype(int)
    df["top_score"]  = df["top_score"].round(4)
    st.dataframe(df, use_container_width=True)
