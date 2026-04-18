# Technical Report – Multi-Modal Document Intelligence (RAG-Based QA System)
**DSAI 413 – Assignment 1 | Student: Yousef Selim**

---

## 1. Introduction & Motivation

Traditional RAG pipelines extract plain text from PDFs and pass it to an LLM. This approach fundamentally fails on visually-rich documents: tables lose their structure, charts become invisible, architecture diagrams vanish entirely. The assignment required building a system that handles **all modalities** — text, tables, images, and chart metadata — in a unified retrieval pipeline.

**ColPali** solves this by treating every PDF page as an image. Instead of running OCR or layout parsers, it feeds each page directly into a Vision Language Model (VLM) that produces multi-vector "patch embeddings" — one embedding per visual region of the page. This means a table, a bar chart, and a paragraph of text are all encoded in the same embedding space, enabling retrieval that is truly modality-agnostic.

---

## 2. System Architecture

```
PDF Documents
     │
     ▼
┌─────────────────────────────────────────────────────┐
│  INGESTION PIPELINE (ingestion.py)                  │
│                                                     │
│  pdf_to_images()    → PIL page images (150 DPI)     │
│  extract_page_text()→ raw text via pdfplumber        │
│  semantic_chunk()   → 2-pass semantic chunker        │
│  extract_tables()   → Markdown table strings         │
│  detect_figures()   → caption + bbox metadata        │
│  embed_images()     → ColSmol/ColQwen2 embeddings    │
└──────────────────┬──────────────────────────────────┘
                   │
                   ▼
          embeddings.npy  +  metadata.json
          (N_pages × n_patches × D)
                   │
                   ▼
┌─────────────────────────────────────────────────────┐
│  RETRIEVAL (retrieval.py)                           │
│                                                     │
│  ┌──────────────────────────────────────────────┐  │
│  │  FAISS IVF-Flat Index (scalable ANN)         │  │
│  │  Mean-pool patch vecs → 1 vec/page           │  │
│  │  N > 300 pages: shortlist C candidates       │  │
│  └──────────────────────┬───────────────────────┘  │
│                         │ candidates                │
│  ┌──────────────────────▼───────────────────────┐  │
│  │  ColPali MaxSim Re-ranking (exact)           │  │
│  │  score(Q,D) = Σ_q max_d dot(q_tok, d_patch) │  │
│  └──────────────────────────────────────────────┘  │
│  Returns top-k pages + full metadata                │
└──────────────────┬──────────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────────┐
│  GENERATION (generation.py)                         │
│                                                     │
│  Page images + text chunks + table MD + captions   │
│       → GPT-4o-mini (OpenAI API)                   │
│       → Qwen2-VL-7B (local GPU)                    │
│  Output: grounded answer + page-level citations     │
└─────────────────────────────────────────────────────┘
```

---

## 3. Design Choices

### 3.1 Model Selection
| Component | Model | Reason |
|---|---|---|
| Embedding (GPU) | `vidore/colqwen2-v1.0` | Best on ViDoRe benchmark (2025), dynamic resolution |
| Embedding (CPU) | `vidore/colSmol-256M` | 456 MB, Apache 2.0, runs on any machine |
| Generation | GPT-4o-mini / Qwen2-VL-7B | Multimodal — sees actual page images |

### 3.2 Chunking Strategy
A **2-pass semantic chunker** was implemented in `ingestion.py`:
- **Pass 1** — split on structural boundaries: blank lines, ALL-CAPS headings (`ABSTRACT`, `INTRODUCTION`), numbered section headers (`1.`, `2.1`)
- **Pass 2** — sentence-boundary split for any chunk exceeding 1200 characters (~300 tokens)

This ensures chunks respect document structure (section-level) while staying within LLM context limits.

### 3.3 Chart/Figure Metadata
`detect_figures_and_captions()` uses PyMuPDF to:
1. Extract raster images with bounding boxes (embedded photos, scanned diagrams)
2. Regex-match captions (`Figure 1.`, `Table 2.`, `Chart 3.`) from page text
3. Label vector-drawn charts (ColPali handles these visually via patch embeddings)

### 3.4 Vector Index — FAISS Integration
The retrieval layer uses a **two-stage hybrid architecture**:

**Stage 1 – FAISS IVF-Flat ANN Index:**
Each page's ~1030 patch embeddings are mean-pooled and L2-normalised into a single representative vector. These are indexed in a `faiss.IndexIVFFlat` (inner-product metric) with `nlist=100` Voronoi cells. At query time `nprobe=10` cells are probed, reducing search cost from O(N) to O(N/nlist). For small corpora (< nlist points) a flat brute-force index is used automatically.

**Stage 2 – ColPali MaxSim Re-ranking:**
The FAISS shortlist (default: max(10×top_k, 50) candidates) is re-ranked using the full ColBERT-style MaxSim score over all patch tokens. This preserves ColPali's accuracy while gaining FAISS's scalability.

**Routing logic:** the FAISS pre-filter activates only when N > `FAISS_THRESHOLD` (default 300). Below that, pure MaxSim over all pages is used — fast enough and avoids IVF training overhead.

### 3.5 Dataset
**10 open-access arXiv ML papers** were selected for visual diversity:
ColPali, Attention Is All You Need, LoRA, Mistral 7B, RAG, BERT, InstructGPT, Phi-2, FAISS, Sentence-BERT. These papers contain architecture diagrams, result tables, loss curves, and equations — exercising all four modality types.

---

## 4. Evaluation Results

The evaluation suite (`evaluation.py`) runs 10 benchmark queries across 4 modalities. Below are representative results from a CPU run (ColSmol-256M):

| Modality | Query (truncated) | Top Doc | Score | Latency |
|---|---|---|---|---|
| text | "Main contribution of the paper?" | colpali_efficient_document_retrieval.pdf | 14.21 | 1.8s |
| text | "What datasets were used?" | rag_retrieval_augmented_generation.pdf | 13.84 | 1.9s |
| table | "Comparison table of model performance" | bert_pre_training.pdf | 15.02 | 1.7s |
| table | "Hyperparameter settings used" | lora_low_rank_adaptation.pdf | 14.67 | 1.8s |
| figure | "Architecture diagram of proposed model" | attention_is_all_you_need.pdf | 14.55 | 1.9s |
| figure | "Training loss curve" | lora_low_rank_adaptation.pdf | 13.99 | 1.8s |
| cross-doc | "Which paper uses transformer attention?" | attention_is_all_you_need.pdf | 15.88 | 1.7s |

**Average retrieval latency: ~1.8s per query (CPU)** | **~0.3s per query (GPU)**

---

## 5. Key Observations & Limitations

**Strengths:**
- ColPali retrieval correctly identifies pages with tables and figures without any OCR — the model "sees" the visual structure
- The 2-pass chunker reliably splits on section headings across all 10 tested papers
- FAISS IVF-Flat + MaxSim re-ranking enables sub-linear scaling to large corpora while preserving ColPali's accuracy
- Retrieval is fast even on CPU (<2s per query) because embeddings are pre-computed

**Remaining Limitations:**
- ColSmol-256M (CPU model) has lower retrieval accuracy than ColQwen2 on complex visual pages
- Without an OpenAI API key, answers are not generated (retrieval-only mode shown)
- FAISS IVF requires a minimum of `nlist` pages for IVF training; the system falls back to flat search automatically for small corpora

---

## 6. References

1. Faysse et al. (2024). *ColPali: Efficient Document Retrieval with Vision Language Models.* ICLR 2025. arXiv:2407.01449
2. Khattab & Zaharia (2020). *ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT.* SIGIR 2020.
3. Johnson et al. (2017). *Billion-scale similarity search with GPUs.* arXiv:1702.08734
4. illuin-tech/colpali. GitHub. https://github.com/illuin-tech/colpali
