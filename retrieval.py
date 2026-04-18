"""
retrieval.py – ColPali MaxSim late-interaction retrieval + FAISS ANN index
DSAI 413 – Assignment 1

Two retrieval backends are supported and can be used together:

  1. ColPali MaxSim (exact)
       score(Q, D) = Σ_q  max_d  dot(q_token, d_patch)   ← late interaction
       Accurate but O(N) linear scan → fine up to ~1 000 pages.

  2. FAISS ANN pre-filter (scalable)
       Each page is represented by the mean of its patch embeddings → 1 vector per page.
       FAISS IVF-Flat index shortlists C candidates (e.g. 50) in sub-linear time,
       then re-ranks those C pages with full ColPali MaxSim for precise ordering.
       Scales to millions of pages; accuracy loss is negligible for C ≥ 50.

Routing logic (auto-selected):
  - N ≤ FAISS_THRESHOLD   → pure ColPali MaxSim (exact, no FAISS overhead)
  - N  > FAISS_THRESHOLD  → FAISS pre-filter → ColPali MaxSim re-rank

FAISS_THRESHOLD can be overridden via the environment variable FAISS_THRESHOLD.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Pages below this count use exact MaxSim; above it, FAISS pre-filters first.
_DEFAULT_FAISS_THRESHOLD = 300


class ColPaliRetriever:
    """
    Load a pre-built ColPali index and answer queries via MaxSim scoring.

    When the index is large, a FAISS IVF-Flat index is automatically built
    over mean-pooled page embeddings to enable scalable approximate retrieval.
    Full MaxSim re-ranking is always applied to the FAISS shortlist for accuracy.
    """

    def __init__(
        self,
        index_dir:       str | Path,
        model_name:      str = "auto",
        faiss_threshold: int | None = None,
        faiss_nlist:     int = 100,
        faiss_nprobe:    int = 10,
    ):
        """
        Parameters
        ----------
        index_dir        : directory containing embeddings.npy + metadata.json
        model_name       : ColPali model variant ("auto" picks GPU/CPU best)
        faiss_threshold  : switch to FAISS pre-filter when N > this value
                           (default: env var FAISS_THRESHOLD or 300)
        faiss_nlist      : number of Voronoi cells for IVF-Flat index
        faiss_nprobe     : cells visited at query time (accuracy vs speed trade-off)
        """
        index_dir = Path(index_dir)

        emb_path  = index_dir / "embeddings.npy"
        meta_path = index_dir / "metadata.json"
        if not emb_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Index not found in '{index_dir}'. Run ingestion first."
            )

        logger.info("Loading ColPali index …")
        self.embeddings = np.load(str(emb_path))        # (N, n_patches, D)
        with open(meta_path, encoding="utf-8") as f:
            self.metadata = json.load(f)

        assert len(self.embeddings) == len(self.metadata), \
            "Embeddings / metadata length mismatch!"

        self.faiss_threshold = faiss_threshold or int(
            os.environ.get("FAISS_THRESHOLD", _DEFAULT_FAISS_THRESHOLD)
        )
        self.faiss_nlist  = faiss_nlist
        self.faiss_nprobe = faiss_nprobe
        self._faiss_index = None           # built lazily on first use

        self._load_model(model_name)
        logger.info(f"Index ready: {len(self.metadata)} pages.")

        # If the index is already large enough, pre-build FAISS now.
        if len(self.metadata) > self.faiss_threshold:
            self._build_faiss_index()

    # ── Model loading ─────────────────────────────────────────────────────────

    def _load_model(self, model_name: str) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype  = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.device = device

        if model_name == "auto":
            if torch.cuda.is_available():
                model_name = "vidore/colqwen2-v1.0"
                logger.info("GPU detected → ColQwen2-v1.0 for query encoding")
            else:
                model_name = "vidore/colSmol-256M"
                logger.info("No GPU → ColSmol-256M for query encoding")

        if "colSmol" in model_name or "colsmol" in model_name.lower():
            from colpali_engine.models import ColIdefics3, ColIdefics3Processor
            self.model     = ColIdefics3.from_pretrained(
                model_name, torch_dtype=dtype, device_map=device
            ).eval()
            self.processor = ColIdefics3Processor.from_pretrained(model_name)
        else:
            from colpali_engine.models import ColQwen2, ColQwen2Processor
            self.model     = ColQwen2.from_pretrained(
                model_name, torch_dtype=dtype, device_map=device
            ).eval()
            self.processor = ColQwen2Processor.from_pretrained(model_name)

    # ── FAISS index ───────────────────────────────────────────────────────────

    def _mean_pool(self) -> np.ndarray:
        """
        Compute a single L2-normalised vector per page by mean-pooling patch embeddings.

        Zero-padded patches (added during ingestion to equalise sequence lengths) are
        excluded from the mean so they do not dilute the representation.

        Returns: float32 array of shape (N, D)
        """
        N, n_patches, D = self.embeddings.shape
        patch_norms = np.linalg.norm(self.embeddings, axis=-1)   # (N, n_patches)
        valid_mask  = patch_norms > 0                             # (N, n_patches)
        valid_count = valid_mask.sum(axis=1, keepdims=True).clip(min=1)  # (N, 1)

        summed = (self.embeddings * valid_mask[..., np.newaxis]).sum(axis=1)  # (N, D)
        means  = (summed / valid_count).astype(np.float32)

        # L2-normalise for cosine-friendly inner-product search
        norms = np.linalg.norm(means, axis=1, keepdims=True).clip(min=1e-9)
        return means / norms

    def _build_faiss_index(self) -> None:
        """
        Build an IVF-Flat FAISS index over mean-pooled page vectors.

        IVF-Flat partitions the space into `nlist` Voronoi cells.
        At query time only `nprobe` cells are searched → sub-linear retrieval.
        Exact distances within visited cells → lossless within those cells.

        Falls back to a flat (brute-force) index if corpus is too small for IVF
        (IVF needs at least nlist training points).
        """
        try:
            import faiss
        except ImportError:
            logger.warning(
                "faiss-cpu not installed. Falling back to exact MaxSim.\n"
                "Install with:  pip install faiss-cpu"
            )
            return

        page_vecs = self._mean_pool()          # (N, D)
        N, D      = page_vecs.shape

        if N >= self.faiss_nlist:
            quantiser = faiss.IndexFlatIP(D)   # inner-product quantiser
            index     = faiss.IndexIVFFlat(
                quantiser, D, self.faiss_nlist, faiss.METRIC_INNER_PRODUCT
            )
            index.train(page_vecs)
            index.add(page_vecs)
            index.nprobe = self.faiss_nprobe
            index_type   = (
                f"IVFFlat(nlist={self.faiss_nlist}, nprobe={self.faiss_nprobe})"
            )
        else:
            # Corpus too small to train IVF; use flat brute-force index instead.
            index      = faiss.IndexFlatIP(D)
            index.add(page_vecs)
            index_type = "FlatIP (brute-force fallback)"

        self._faiss_index = index
        self._page_vecs   = page_vecs
        logger.info(
            f"FAISS index built: {index_type} | {N} pages | dim={D}"
        )

    def _faiss_shortlist(self, query_emb: np.ndarray, k: int) -> np.ndarray:
        """
        Use FAISS to retrieve a shortlist of candidate page indices.

        The query is represented by the mean-pooled, L2-normalised vector of its
        token embeddings — symmetric with how document pages are indexed.

        Parameters
        ----------
        query_emb : (n_tokens, D) float32
        k         : number of candidates to shortlist

        Returns
        -------
        candidate_indices : (k,) int64 array of page indices
        """
        q_mean = query_emb.mean(axis=0, keepdims=True).astype(np.float32)
        norm   = np.linalg.norm(q_mean, axis=1, keepdims=True).clip(min=1e-9)
        q_norm = q_mean / norm

        _, indices = self._faiss_index.search(q_norm, k)
        return indices[0]   # (k,)

    # ── Query embedding ───────────────────────────────────────────────────────

    @torch.no_grad()
    def _embed_query(self, query: str) -> np.ndarray:
        """Embed query text → (n_query_tokens, D)."""
        inputs = self.processor.process_queries([query]).to(self.device)
        emb    = self.model(**inputs)           # (1, n_tokens, D)
        return emb.cpu().float().numpy()[0]     # (n_tokens, D)

    # ── MaxSim scoring ────────────────────────────────────────────────────────

    @staticmethod
    def _maxsim(query_emb: np.ndarray, doc_embs: np.ndarray) -> np.ndarray:
        """
        Vectorised ColPali MaxSim late-interaction scoring.

            score[i] = Σ_q  max_d  dot(query_emb[q], doc_embs[i, d])

        Zero-padded patch positions are masked before the max so they never
        contribute to the score.

        Parameters
        ----------
        query_emb : (n_q, D)
        doc_embs  : (N, n_d, D)

        Returns
        -------
        scores : (N,) float32
        """
        N, n_d, D = doc_embs.shape
        n_q       = query_emb.shape[0]

        Q   = np.broadcast_to(query_emb[np.newaxis], (N, n_q, D))
        sim = np.einsum("bqd,bpd->bqp", Q, doc_embs)          # (N, n_q, n_d)

        patch_norms = np.linalg.norm(doc_embs, axis=-1)         # (N, n_d)
        pad_mask    = (patch_norms == 0)[:, np.newaxis, :]      # (N, 1, n_d)
        sim         = np.where(pad_mask, -1e9, sim)

        return sim.max(axis=-1).sum(axis=-1)                    # (N,)

    # ── Public retrieval API ──────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """
        Retrieve the top-k most relevant document pages for a query.

        Routing logic
        -------------
        N ≤ faiss_threshold → exact MaxSim over all N pages (O(N))
        N  > faiss_threshold → FAISS shortlists candidates, MaxSim re-ranks them

        Returns list of dicts (descending relevance):
            {doc, page, score, retrieval_method,
             image_path, text_chunks, tables_md, figures, page_summary}
        """
        q_emb = self._embed_query(query)
        N     = len(self.metadata)

        use_faiss = (
            self._faiss_index is not None
            and N > self.faiss_threshold
        )

        if use_faiss:
            # Pull enough candidates so MaxSim re-rank has good recall.
            # Rule of thumb: ≥10× top_k, ≥50, never more than N.
            faiss_k    = min(N, max(top_k * 10, 50))
            candidates = self._faiss_shortlist(q_emb, faiss_k)
            subset_emb = self.embeddings[candidates]           # (faiss_k, n_d, D)
            sub_scores = self._maxsim(q_emb, subset_emb)      # (faiss_k,)
            top_sub    = np.argsort(sub_scores)[::-1][:top_k]
            top_idx    = candidates[top_sub]
            scores     = sub_scores[top_sub]
            method     = f"FAISS-IVF+MaxSim(candidates={faiss_k})"
            logger.debug(
                f"FAISS pre-filter: {N} total → {faiss_k} candidates → {top_k} results"
            )
        else:
            scores  = self._maxsim(q_emb, self.embeddings)    # (N,)
            top_idx = np.argsort(scores)[::-1][:top_k]
            scores  = scores[top_idx]
            method  = "exact-MaxSim"

        results = []
        for idx, score in zip(top_idx, scores):
            m = self.metadata[int(idx)]
            results.append({
                "doc":              m["doc"],
                "page":             m["page"],
                "score":            float(score),
                "retrieval_method": method,
                "image_path":       m.get("image_path", ""),
                "text_chunks":      m.get("text_chunks", []),
                "tables_md":        m.get("tables_md", []),
                "figures":          m.get("figures", []),
                "n_tables":         m.get("n_tables", 0),
                "n_figures":        m.get("n_figures", 0),
                "page_summary":     m.get("page_summary", ""),
            })

        return results

    # ── Utility ───────────────────────────────────────────────────────────────

    def index_info(self) -> dict:
        """Return a summary dict of the loaded index (for Streamlit sidebar)."""
        N, n_patches, D = self.embeddings.shape
        return {
            "n_pages":         N,
            "n_patch_tokens":  n_patches,
            "embedding_dim":   D,
            "faiss_enabled":   self._faiss_index is not None,
            "faiss_threshold": self.faiss_threshold,
        }
