

from __future__ import annotations

import time
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

BENCHMARK_QUERIES = [
    # ── Text-heavy ────────────────────────────────────────────────────────────
    {"query": "What is the main contribution of this paper?",
     "modality": "text",
     "description": "Abstract / introduction"},

    {"query": "What datasets were used for evaluation?",
     "modality": "text",
     "description": "Experiments section"},

    {"query": "What are the limitations mentioned in this work?",
     "modality": "text",
     "description": "Conclusion / discussion"},

    {"query": "What future work is proposed?",
     "modality": "text",
     "description": "Conclusion section"},

    # ── Table-based ───────────────────────────────────────────────────────────
    {"query": "Show me a comparison table of model performance metrics",
     "modality": "table",
     "description": "Results table – bert_pre_training or attention_is_all_you_need"},

    {"query": "What hyperparameter settings were used in the experiments?",
     "modality": "table",
     "description": "Hyperparameter / training details table"},

    {"query": "What BLEU scores are reported for the transformer model?",
     "modality": "table",
     "description": "BLEU table in attention_is_all_you_need"},

    # ── Figure / chart-based ─────────────────────────────────────────────────
    {"query": "Show me the transformer or multi-head attention architecture diagram",
     "modality": "figure",
     "description": "Architecture figure in attention_is_all_you_need"},

    {"query": "What does the FAISS index search speed or recall curve look like?",
     "modality": "figure",
     "description": "Speed/recall plot in faiss_billion_scale_search"},

    # ── Cross-document ────────────────────────────────────────────────────────
    {"query": "Which paper proposes a new efficient language model architecture?",
    "modality": "cross-doc",
    "description": "Should rank mistral_7b highest"},
]


@dataclass
class EvalResult:
    query:      str
    modality:   str
    top_doc:    str
    top_page:   int
    top_score:  float
    latency_ms: float
    all_hits:   list[dict] = field(default_factory=list)


def run_evaluation_suite(retriever, top_k: int = 3) -> list[dict]:
    """
    Run all benchmark queries and collect retrieval results.
    Returns list of result dicts compatible with Streamlit display.
    """
    results = []

    for item in BENCHMARK_QUERIES:
        query    = item["query"]
        modality = item["modality"]

        t0   = time.perf_counter()
        hits = retriever.retrieve(query, top_k=top_k)
        t1   = time.perf_counter()
        lat  = (t1 - t0) * 1000

        if hits:
            top = hits[0]
            results.append({
                "query":      query,
                "modality":   modality,
                "top_doc":    top["doc"],
                "top_page":   top["page"],
                "top_score":  top["score"],
                "latency_ms": lat,
                "all_hits":   hits,
            })
            logger.info(
                f"[{modality:10s}] {query[:50]:<50} → "
                f"{top['doc'][:30]} p.{top['page']}  "
                f"score={top['score']:.3f}  {lat:.0f}ms"
            )
        else:
            results.append({
                "query": query, "modality": modality,
                "top_doc": "N/A", "top_page": 0,
                "top_score": 0.0, "latency_ms": lat, "all_hits": [],
            })

    avg_lat   = sum(r["latency_ms"] for r in results) / len(results)
    avg_score = sum(r["top_score"]  for r in results) / len(results)
    logger.info(
        f"\nEvaluation complete | {len(results)} queries | "
        f"avg latency: {avg_lat:.0f} ms | avg top-1 score: {avg_score:.4f}"
    )
    return results


def compute_metrics(results: list[dict], ground_truth: dict) -> dict:
    """
    Compute Hit@1, Hit@3, MRR given ground truth.

    ground_truth: { query_string: (expected_doc_filename, expected_page_int) }
    """
    hit1 = hit3 = mrr_sum = n = 0

    for r in results:
        if r["query"] not in ground_truth:
            continue
        n += 1
        exp_doc, exp_page = ground_truth[r["query"]]
        rank = None
        for i, h in enumerate(r["all_hits"], 1):
            if h["doc"] == exp_doc and h["page"] == exp_page:
                rank = i
                break
        if rank == 1:
            hit1 += 1
        if rank and rank <= 3:
            hit3 += 1
        if rank:
            mrr_sum += 1 / rank

    if n == 0:
        return {"note": "No ground truth matches found."}
    return {
        "n":    n,
        "Hit@1": round(hit1 / n, 3),
        "Hit@3": round(hit3 / n, 3),
        "MRR":   round(mrr_sum / n, 3),
    }
