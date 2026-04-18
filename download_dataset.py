"""
download_dataset.py – Download 10 arXiv ML papers as the demo dataset
DSAI 413 – Assignment 1

Papers chosen for maximum visual diversity:
  - Short (9–16 pages each → fast to embed)
  - Rich in tables, architecture diagrams, loss curves, and equations
  - All open-access via arxiv.org

Run: python download_dataset.py
"""

import time
import requests
from pathlib import Path

ARXIV_PAPERS = [
    # ColPali paper – very relevant, retrieval figures + tables (~12 pages)
    ("2407.01449", "colpali_efficient_document_retrieval"),
    # Attention Is All You Need – architecture diagram, BLEU tables (~15 pages)
    ("1706.03762", "attention_is_all_you_need"),
    # LoRA – adapter tables, loss curves (~12 pages)
    ("2106.09685", "lora_low_rank_adaptation"),
    # Mistral 7B – benchmark tables (~9 pages)
    ("2310.06825", "mistral_7b"),
    # RAG original – retrieval pipeline diagram, tables (~14 pages)
    ("2005.11401", "rag_retrieval_augmented_generation"),
    # BERT – pretraining figure, GLUE tables (~16 pages)
    ("1810.04805", "bert_pre_training"),
    # InstructGPT/RLHF – human rating charts (~12 pages)
    ("2203.02155", "instructgpt_rlhf"),
    # Phi-2 small language models – benchmark tables (~9 pages)
    ("2309.05463", "phi2_small_language_models"),
    # FAISS billion-scale search – index figures, speed charts (~12 pages)
    ("1702.08734", "faiss_billion_scale_search"),
    # Sentence-BERT – similarity figures, STS tables (~11 pages)
    ("1908.10084", "sentence_bert_embeddings"),
]

PDF_DIR = Path("pdfs")


def download_arxiv_pdf(arxiv_id: str, save_path: Path, retries: int = 3) -> bool:
    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    for attempt in range(retries):
        try:
            print(f"  Downloading {arxiv_id} … (attempt {attempt + 1})")
            r = requests.get(url, timeout=60, headers={
                "User-Agent": "ColPali-RAG-DSAI413/1.0 (academic research)"
            })
            r.raise_for_status()
            save_path.write_bytes(r.content)
            print(f"  ✓ {save_path.name}  ({save_path.stat().st_size / 1e6:.1f} MB)")
            return True
        except requests.RequestException as e:
            print(f"  ✗ Attempt {attempt + 1} failed: {e}")
            if attempt < retries - 1:
                time.sleep(5)
    return False


def main():
    PDF_DIR.mkdir(exist_ok=True)
    print(f"Downloading {len(ARXIV_PAPERS)} arXiv papers → '{PDF_DIR}/'")
    print("=" * 60)

    success, failed = 0, []
    for arxiv_id, name in ARXIV_PAPERS:
        path = PDF_DIR / f"{name}.pdf"
        if path.exists() and path.stat().st_size > 10_000:
            print(f"  ✓ Already exists: {path.name}")
            success += 1
            continue
        if download_arxiv_pdf(arxiv_id, path):
            success += 1
        else:
            failed.append(arxiv_id)
        time.sleep(2)   # polite delay

    print("\n" + "=" * 60)
    print(f"Done: {success}/{len(ARXIV_PAPERS)} papers downloaded.")
    if failed:
        print(f"Failed IDs: {failed}")
    print("\nNext: python cli.py index   OR   streamlit run app.py → Build Index")


if __name__ == "__main__":
    main()
