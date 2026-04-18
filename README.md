# ColPali Multi-Modal RAG – DSAI 413 Assignment 1

A multi-modal Retrieval-Augmented Generation (RAG) system that can answer questions about visually-rich PDF documents — including text, tables, charts, and figures — using **ColPali** visual embeddings and **FAISS** scalable vector search.

---

## Features

| Feature | Implementation |
|---|---|
| Multi-modal ingestion | ColPali patch embeddings + pdfplumber text/tables + PyMuPDF figure detection |
| Smart chunking | 2-pass semantic chunker (structural → sentence boundary) |
| Vector index | **FAISS IVF-Flat** (ANN pre-filter) + **ColPali MaxSim** re-ranking |
| QA chatbot | Streamlit interface + CLI |
| Source attribution | Page-level citations with images, tables, and figure captions |
| Evaluation suite | 10 benchmark queries across text / table / figure / cross-doc modalities |

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set API key (optional – needed for answer generation)
```bash
# .env
OPENAI_API_KEY=sk-...
```

### 3. Download dataset (10 arXiv ML papers)
```bash
python download_dataset.py
```

### 4. Build ColPali index
```bash
python cli.py index
```

### 5. Launch the Streamlit app
```bash
streamlit run app.py
```

Or use the **one-command setup**:
```bash
python setup.py
```

---

## CLI Usage

```bash
# Download papers
python cli.py download

# Build index
python cli.py index --pdf-dir pdfs

# Single query
python cli.py query "What datasets were used for evaluation?" --top-k 3

# Interactive chat
python cli.py chat

# Run evaluation benchmark
python cli.py eval
```

---

## Project Structure

```
├── ingestion.py          PDF → images → ColPali embeddings + text/table/figure extraction
├── retrieval.py          FAISS IVF-Flat pre-filter + ColPali MaxSim re-ranking
├── generation.py         GPT-4o-mini / Qwen2-VL grounded answer generation
├── evaluation.py         10-query benchmark suite (text / table / figure / cross-doc)
├── app.py                Streamlit QA interface
├── cli.py                Command-line interface
├── download_dataset.py   Download 10 arXiv papers
├── setup.py              One-command setup
├── requirements.txt      Python dependencies
├── .env                  API keys (not committed)
└── TECHNICAL_REPORT.md   Architecture, design choices, results
```

---

## Retrieval Architecture

```
Query text
    │
    ▼ ColPali query encoder
(n_tokens × D) query embedding
    │
    ├─── [N ≤ 300 pages] ──→ Exact MaxSim over all pages   O(N)
    │
    └─── [N > 300 pages] ──→ FAISS IVF-Flat shortlist      O(N/nlist)
                                      │
                                      ▼ top-C candidates
                             ColPali MaxSim re-rank         O(C)
                                      │
                                      ▼
                             top-k pages + metadata
```

FAISS mean-pools each page's ~1030 patch vectors into one representative vector, builds an IVF-Flat index (nlist=100, nprobe=10), and shortlists candidates. Full MaxSim then re-ranks for accuracy.

---

## Models Used

| Role | Model | Notes |
|---|---|---|
| Embedding (GPU) | `vidore/colqwen2-v1.0` | Best ViDoRe accuracy, needs ~9 GB VRAM |
| Embedding (CPU) | `vidore/colSmol-256M` | 456 MB, Apache 2.0, ~15s/page on CPU |
| Generation | GPT-4o-mini | Via OpenAI API (set `OPENAI_API_KEY`) |
| Generation (local) | Qwen2-VL-7B | Set `USE_LOCAL_VLM=1`, needs ~16 GB VRAM |

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | – | Enables GPT-4o-mini answer generation |
| `USE_LOCAL_VLM` | `0` | Set to `1` to use Qwen2-VL-7B locally |
| `FAISS_THRESHOLD` | `300` | Page count above which FAISS pre-filter activates |
