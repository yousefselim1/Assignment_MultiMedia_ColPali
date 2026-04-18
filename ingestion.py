"""
ingestion.py – Multi-modal PDF ingestion pipeline
DSAI 413 – Assignment 1

Pipeline per page:
  1. Render page as PIL image          (captures charts, figures, layouts)
  2. Extract raw text + tables         (pdfplumber – structural segmentation)
  3. Semantic chunking                 (split text into LLM-friendly passages)
  4. Chart/figure metadata extraction  (detect images + captions on each page)
  5. ColPali visual embedding          (ColQwen2/ColSmol – multi-vector patches)
  6. Persist to disk                   (embeddings.npy + rich metadata.json)
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


# ═══════════════════════════════════════════════════════════════════════════════
# 1. PDF → page images
# ═══════════════════════════════════════════════════════════════════════════════

def pdf_to_images(pdf_path: str | Path, dpi: int = 150) -> list[Image.Image]:
    """Render every page of a PDF as a PIL RGB image (PyMuPDF preferred)."""
    pdf_path = Path(pdf_path)
    try:
        import fitz
        doc  = fitz.open(str(pdf_path))
        zoom = dpi / 72
        mat  = fitz.Matrix(zoom, zoom)
        imgs = []
        for page in doc:
            pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
            imgs.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
        doc.close()
        return imgs
    except ImportError:
        from pdf2image import convert_from_path
        return convert_from_path(str(pdf_path), dpi=dpi, fmt="RGB")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Text extraction + structural segmentation
# ═══════════════════════════════════════════════════════════════════════════════

def extract_page_text(pdf_path: str | Path, page_idx: int) -> str:
    """Extract plain text from a single page (0-indexed) with pdfplumber."""
    try:
        import pdfplumber
        with pdfplumber.open(str(pdf_path)) as pdf:
            if page_idx < len(pdf.pages):
                return (pdf.pages[page_idx].extract_text() or "").strip()
    except Exception:
        pass
    return ""


def extract_page_tables(pdf_path: str | Path, page_idx: int) -> list[list[list[str]]]:
    """Extract tables from a single page; each table is a list of rows."""
    tables = []
    try:
        import pdfplumber
        with pdfplumber.open(str(pdf_path)) as pdf:
            if page_idx < len(pdf.pages):
                for tbl in pdf.pages[page_idx].extract_tables():
                    cleaned = [[cell or "" for cell in row] for row in tbl]
                    tables.append(cleaned)
    except Exception:
        pass
    return tables


def table_to_markdown(table: list[list[str]]) -> str:
    """Convert a table (list-of-rows) to compact Markdown for storage."""
    if not table:
        return ""
    header = "| " + " | ".join(str(c) for c in table[0]) + " |"
    sep    = "| " + " | ".join(["---"] * len(table[0])) + " |"
    rows   = ["| " + " | ".join(str(c) for c in row) + " |" for row in table[1:]]
    return "\n".join([header, sep] + rows)


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Smart semantic chunking
# ═══════════════════════════════════════════════════════════════════════════════

def semantic_chunk(text: str, max_chars: int = 1200) -> list[str]:
    """
    Split page text into semantic, LLM-friendly chunks.

    Strategy (two-pass):
      Pass 1 – structural split on section headings and blank lines.
               Heading detection: ALL-CAPS short lines OR "1. Introduction" style.
      Pass 2 – sentence-boundary split for any chunk still over max_chars.

    Targets ~300 tokens per chunk (≈ 1 200 characters).
    Returns a list of non-empty chunk strings.
    """
    if not text:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        is_heading = bool(
            re.match(r"^[A-Z][A-Z\s]{3,40}$", para) or
            re.match(r"^\d+[\.\d]*\s+[A-Z]", para)
        )
        if current and (len(current) + len(para) > max_chars or is_heading):
            chunks.append(current.strip())
            current = ""
        current = (current + " " + para).strip()

    if current.strip():
        chunks.append(current.strip())

    # Pass 2 – sentence split for oversized chunks
    final: list[str] = []
    for chunk in chunks:
        if len(chunk) <= max_chars:
            final.append(chunk)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", chunk)
            buf = ""
            for sent in sentences:
                if len(buf) + len(sent) > max_chars and buf:
                    final.append(buf.strip())
                    buf = sent
                else:
                    buf = (buf + " " + sent).strip()
            if buf.strip():
                final.append(buf.strip())

    return [c for c in final if len(c) > 20]


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Chart / figure metadata extraction
# ═══════════════════════════════════════════════════════════════════════════════

def detect_figures_and_captions(pdf_path: str | Path, page_idx: int) -> list[dict]:
    """
    Detect visual elements on a page and extract their captions.

    Two categories captured:
      - embedded_image : raster images (photos, scanned diagrams) with bounding box
      - chart_caption  : captions for vector-drawn charts (ColPali handles the pixels)

    Returns list of dicts: {type, caption, bbox}
    """
    figures: list[dict] = []
    try:
        import fitz
        doc  = fitz.open(str(pdf_path))
        page = doc[page_idx]
        text = page.get_text()

        # Extract all Figure/Table/Chart captions from the page text
        captions = re.findall(
            r"((?:Figure|Fig\.|Table|Chart|Algorithm)\s*\d+[a-z]?[.:\s][^\n]{0,250})",
            text, re.IGNORECASE
        )

        # Raster image objects (e.g. scanned figures, photos)
        img_list = page.get_images(full=False)
        for i, img in enumerate(img_list):
            xref  = img[0]
            rects = page.get_image_rects(xref)
            bbox  = [round(c, 1) for c in list(rects[0])] if rects else []
            caption = captions[i].strip() if i < len(captions) else ""
            figures.append({
                "type":    "embedded_image",
                "caption": caption,
                "bbox":    bbox,
            })

        # Vector-drawn charts: captions with no matched raster image
        matched_caps = {f["caption"] for f in figures if f["caption"]}
        for cap in captions:
            cap = cap.strip()
            if cap and cap not in matched_caps:
                figures.append({
                    "type":    "chart_caption",
                    "caption": cap,
                    "bbox":    [],
                })

        doc.close()
    except Exception as e:
        logger.debug(f"Figure extraction skipped (page {page_idx}): {e}")

    return figures


# ═══════════════════════════════════════════════════════════════════════════════
# 5. ColPali model loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_colpali_model(model_name: str = "auto"):
    """
    Load the best ColPali-family model available.

    "auto":
      GPU (CUDA) → vidore/colqwen2-v1.0    best quality, ~9 GB VRAM, ~1–2 s/page
      CPU        → vidore/colsmolvlm-256m-v1.0  fast on CPU, ~500 MB, ~10–15 s/page
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype  = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    if model_name == "auto":
        if torch.cuda.is_available():
            model_name = "vidore/colqwen2-v1.0"
            logger.info(f"GPU detected ({torch.cuda.get_device_name(0)}) → ColQwen2-v1.0")
        else:
            model_name = "vidore/colSmol-256M"
            logger.info("No GPU → ColSmol-256M (CPU-friendly)")

    logger.info(f"Loading {model_name} on {device} …")
    if "colSmol" in model_name or "colsmol" in model_name.lower():
        from colpali_engine.models import ColIdefics3, ColIdefics3Processor
        model     = ColIdefics3.from_pretrained(model_name, torch_dtype=dtype, device_map=device).eval()
        processor = ColIdefics3Processor.from_pretrained(model_name)
    else:
        from colpali_engine.models import ColQwen2, ColQwen2Processor
        model     = ColQwen2.from_pretrained(model_name, torch_dtype=dtype, device_map=device).eval()
        processor = ColQwen2Processor.from_pretrained(model_name)

    return model, processor, device


# ═══════════════════════════════════════════════════════════════════════════════
# 6. ColPali image embedding
# ═══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def embed_images(
    images:     list[Image.Image],
    model,
    processor,
    device:     str,
    batch_size: int = 2,
) -> np.ndarray:
    """
    Embed page images with ColPali → shape (N, n_patch_tokens, D).

    Each page produces one vector per visual patch (≈1030 patches for ColQwen2).
    These multi-vectors enable late-interaction MaxSim scoring at retrieval time.
    Batch size 2 is safe for both GPU and CPU memory.
    """
    all_embeddings = []
    for i in range(0, len(images), batch_size):
        batch  = images[i : i + batch_size]
        inputs = processor.process_images(batch).to(device)
        embs   = model(**inputs)               # (B, seq_len, D)
        all_embeddings.append(embs.cpu().float().numpy())
    return np.concatenate(all_embeddings, axis=0)


# ═══════════════════════════════════════════════════════════════════════════════
# 7. Public API
# ═══════════════════════════════════════════════════════════════════════════════

def ingest_pdf_folder(
    pdf_dir:    str | Path = "pdfs",
    index_dir:  str | Path = "colpali_index",
    dpi:        int        = 150,
    model_name: str        = "auto",
) -> None:
    """
    Full multi-modal ingestion pipeline. For every PDF page stores:

      • ColPali multi-vector embedding  – visual (catches tables/charts/text)
      • Semantic text chunks            – structural segmentation (Pass 1+2)
      • Table Markdown                  – explicit table content
      • Figure/chart metadata           – captions + bounding boxes
      • Page image JPEG                 – for UI display

    Index layout:
        index_dir/
            embeddings.npy     float32 (total_pages, n_patch_tokens, D)
            metadata.json      rich per-page list
            page_images/       JPEG renders
    """
    pdf_dir   = Path(pdf_dir)
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    img_dir = index_dir / "page_images"
    img_dir.mkdir(exist_ok=True)

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(
            f"No PDFs in '{pdf_dir}'. Run `python download_dataset.py` first."
        )

    model, processor, device = load_colpali_model(model_name)

    all_embeddings: list[np.ndarray] = []
    metadata:       list[dict]       = []

    for pdf_path in tqdm(pdfs, desc="PDFs"):
        logger.info(f"→ {pdf_path.name}")
        images = pdf_to_images(pdf_path, dpi=dpi)

        for page_idx, img in enumerate(tqdm(images, desc="  pages", leave=False)):

            # Save page image
            img_name = f"{pdf_path.stem}_p{page_idx:04d}.jpg"
            img_path = img_dir / img_name
            img.save(img_path, "JPEG", quality=85)

            # Text + chunking
            raw_text = extract_page_text(pdf_path, page_idx)
            chunks   = semantic_chunk(raw_text)

            # Tables
            tables   = extract_page_tables(pdf_path, page_idx)
            tbl_mds  = [table_to_markdown(t) for t in tables if t]

            # Figures / chart captions
            figures  = detect_figures_and_captions(pdf_path, page_idx)

            metadata.append({
                "doc":          pdf_path.name,
                "page":         page_idx + 1,        # 1-indexed
                "image_path":   str(img_path),
                # Chunking
                "text_chunks":  chunks,
                "n_chunks":     len(chunks),
                # Tables
                "tables_md":    tbl_mds,
                "n_tables":     len(tbl_mds),
                # Figures
                "figures":      figures,
                "n_figures":    len(figures),
                # Raw snippet for UI display
                "page_summary": raw_text[:400] if raw_text else "",
            })

        # ColPali-embed all pages of this PDF
        embs = embed_images(images, model, processor, device)
        all_embeddings.append(embs)

    # Persist — pad all embeddings to the same seq_len before stacking
    # (ColSmol can produce different sequence lengths per page depending on image size)
    max_seq = max(e.shape[1] for e in all_embeddings)
    D       = all_embeddings[0].shape[2]
    padded  = []
    for e in all_embeddings:
        if e.shape[1] < max_seq:
            pad = np.zeros((e.shape[0], max_seq - e.shape[1], D), dtype=np.float32)
            e   = np.concatenate([e, pad], axis=1)
        padded.append(e)
    arr = np.concatenate(padded, axis=0)
    np.save(index_dir / "embeddings.npy", arr)
    with open(index_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info(
        f"Index saved → '{index_dir}' | "
        f"{arr.shape[0]} pages across {len(pdfs)} PDFs | "
        f"embedding shape: {arr.shape}"
    )
