"""
generation.py – Grounded multi-modal answer generation
DSAI 413 – Assignment 1

Strategy:
  1. Take the top-k retrieved page images + their rich metadata.
  2. Send page images + extracted text/table context to a VLM.
  3. VLM sees the actual page pixels → reads tables, charts, text faithfully.
  4. Return grounded answer + structured page-level citations.

Environment variables:
    OPENAI_API_KEY   – use GPT-4o-mini via API (recommended, no GPU needed)
    USE_LOCAL_VLM=1  – use Qwen2-VL-7B locally (needs ~16 GB VRAM)
"""

from __future__ import annotations

import base64
import io
import logging
import os
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a precise multi-modal document QA assistant.
You will receive images of document pages and may also receive extracted text, table content, and figure captions from those pages.
Answer the question using ONLY information visible in the provided context.
Always cite your source as [Page X of <document_name>].
If the answer spans tables or figures, describe what you see in them.
If the answer cannot be found, say exactly: "I could not find this in the retrieved pages."
Be concise, factual, and structured."""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _image_to_b64(image_path: str, max_size: int = 1024) -> str:
    """Resize and base64-encode a page image for API calls."""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    if max(w, h) > max_size:
        scale = max_size / max(w, h)
        img   = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def _build_text_context(hits: list[dict]) -> str:
    """
    Assemble a rich text context block from retrieved page metadata.
    Includes: text chunks, table markdown, figure captions.
    This is passed alongside the page images so the VLM has both modalities.
    """
    lines = []
    for i, h in enumerate(hits, 1):
        lines.append(f"\n--- Source [{i}]: {h['doc']}, Page {h['page']} ---")

        if h.get("text_chunks"):
            lines.append("TEXT CONTENT:")
            for chunk in h["text_chunks"][:3]:   # top 3 chunks per page
                lines.append(f"  {chunk[:600]}")

        if h.get("tables_md"):
            lines.append(f"TABLES ({h['n_tables']} found):")
            for tbl in h["tables_md"][:2]:       # top 2 tables per page
                lines.append(tbl[:800])

        if h.get("figures"):
            caps = [f["caption"] for f in h["figures"] if f.get("caption")]
            if caps:
                lines.append(f"FIGURE CAPTIONS ({h['n_figures']} found):")
                for cap in caps[:3]:
                    lines.append(f"  • {cap}")

    return "\n".join(lines)


# ── OpenAI GPT-4o-mini ────────────────────────────────────────────────────────

def _generate_openai(query: str, hits: list[dict]) -> tuple[str, list[dict]]:
    import openai
    client = openai.OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url="https://openrouter.ai/api/v1"
    )

    text_context = _build_text_context(hits)

    content: list[dict] = [
        {
            "type": "text",
            "text": (
                f"I retrieved {len(hits)} document page(s) for your question.\n\n"
                f"EXTRACTED CONTEXT (text + tables + figure captions):\n{text_context}\n\n"
                "PAGE IMAGES (visual context – use these to read charts, figures, layouts):"
            ),
        }
    ]

    for h in hits:
        if Path(h["image_path"]).exists():
            b64 = _image_to_b64(h["image_path"])
            content.append({
                "type": "image_url",
                "image_url": {
                    "url":    f"data:image/jpeg;base64,{b64}",
                    "detail": "high",
                },
            })
            content.append({
                "type": "text",
                "text": f"↑ {h['doc']}, Page {h['page']}",
            })

    content.append({"type": "text", "text": f"\nQuestion: {query}"})

    response = client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": content},
        ],
        max_tokens=900,
        temperature=0.1,
    )
    return response.choices[0].message.content, hits


# ── Local Qwen2-VL ────────────────────────────────────────────────────────────

def _generate_local_vlm(query: str, hits: list[dict]) -> tuple[str, list[dict]]:
    """Use Qwen2-VL-7B locally. Requires ~16 GB VRAM."""
    import torch
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info

    model_name = "Qwen/Qwen2-VL-7B-Instruct"
    logger.info(f"Loading local VLM: {model_name}")
    model     = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_name)

    text_context = _build_text_context(hits)
    msgs_content = [
        {"type": "text", "text": SYSTEM_PROMPT},
        {"type": "text", "text": f"EXTRACTED CONTEXT:\n{text_context}\n\nPAGE IMAGES:"},
    ]
    for h in hits:
        if Path(h["image_path"]).exists():
            msgs_content.append({"type": "image", "image": h["image_path"]})
            msgs_content.append({"type": "text",  "text": f"↑ {h['doc']} p.{h['page']}"})

    msgs_content.append({"type": "text", "text": f"\nQuestion: {query}"})
    messages = [{"role": "user", "content": msgs_content}]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=600, temperature=0.1)
    trimmed = out[:, inputs.input_ids.shape[1]:]
    answer  = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
    return answer, hits


# ── Public API ────────────────────────────────────────────────────────────────

def generate_answer(query: str, hits: list[dict]) -> tuple[str, list[dict]]:
    """
    Generate a grounded answer using retrieved page images + metadata.

    Selects backend automatically:
      1. OPENAI_API_KEY set  → GPT-4o-mini  (recommended)
      2. USE_LOCAL_VLM=1     → Qwen2-VL-7B locally
      3. Neither             → display retrieval results only (no LLM)
    """
    if os.environ.get("OPENAI_API_KEY"):
        return _generate_openai(query, hits)

    if os.environ.get("USE_LOCAL_VLM") == "1":
        return _generate_local_vlm(query, hits)

    # ── No LLM configured: show rich retrieval results ────────────────────────
    lines = [
        "⚠️ **No VLM configured.** Set `OPENAI_API_KEY` in `.env` to get answers.\n",
        "**Retrieved pages (ColPali retrieval is working):**\n",
    ]
    for i, h in enumerate(hits, 1):
        lines.append(f"**[{i}] {h['doc']} – Page {h['page']}** (score: {h['score']:.4f})")
        if h.get("page_summary"):
            lines.append(f"> {h['page_summary'][:300]}…")
        if h.get("n_tables", 0) > 0:
            lines.append(f"📊 {h['n_tables']} table(s) detected on this page")
        if h.get("n_figures", 0) > 0:
            caps = [f["caption"] for f in h.get("figures", []) if f.get("caption")]
            if caps:
                lines.append(f"🖼️ Figures: {' | '.join(caps[:2])}")
        lines.append("")

    return "\n".join(lines), hits











#"What is the main contribution of the ColPali paper?"
#"Show me the transformer architecture diagram." 
#"What BLEU scores are reported?