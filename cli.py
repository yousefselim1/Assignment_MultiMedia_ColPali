"""
cli.py – Command-line interface for ColPali Multi-Modal RAG
DSAI 413 – Assignment 1

Commands:
    python cli.py download              Download the 10 arXiv demo papers
    python cli.py index                 Build ColPali index from pdfs/
    python cli.py query "your question" Single query + answer
    python cli.py chat                  Interactive chat loop
    python cli.py eval                  Run evaluation benchmark
"""

import argparse
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


def cmd_download(args):
    from download_dataset import main
    main()


def cmd_index(args):
    from ingestion import ingest_pdf_folder
    ingest_pdf_folder(args.pdf_dir, args.index_dir)
    print(f"\n✓ Index built at '{args.index_dir}'")


def cmd_query(args):
    from retrieval  import ColPaliRetriever
    from generation import generate_answer

    retriever = ColPaliRetriever(args.index_dir)
    hits      = retriever.retrieve(args.query, top_k=args.top_k)

    print(f"\n🔍 Query: {args.query}")
    print(f"\n📄 Top {len(hits)} retrieved pages:")
    for i, h in enumerate(hits, 1):
        tables  = h.get("n_tables", 0)
        figures = h.get("n_figures", 0)
        print(f"  [{i}] {h['doc']} – Page {h['page']}  "
              f"(score: {h['score']:.4f}  |  {tables} table(s)  {figures} figure(s))")

        if args.verbose and h.get("text_chunks"):
            print(f"       Chunk: {h['text_chunks'][0][:200]}…")
        if args.verbose and h.get("figures"):
            caps = [f["caption"] for f in h["figures"] if f.get("caption")]
            if caps:
                print(f"       Captions: {caps[0][:120]}")

    if not args.no_generate:
        print("\n🤖 Generating answer …")
        answer, _ = generate_answer(args.query, hits)
        print(f"\n📝 Answer:\n{answer}")


def cmd_chat(args):
    from retrieval  import ColPaliRetriever
    from generation import generate_answer

    retriever = ColPaliRetriever(args.index_dir)
    print("\n🗣️  ColPali RAG – Interactive Chat  (type 'quit' to exit)")
    print("=" * 60)

    while True:
        try:
            query = input("\n❓ You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query or query.lower() in ("quit", "exit", "q"):
            break

        hits           = retriever.retrieve(query, top_k=args.top_k)
        answer, cites  = generate_answer(query, hits)

        print(f"\n🤖 Answer:\n{answer}")
        print("\n📎 Sources:")
        for c in cites:
            print(f"   • {c['doc']} – Page {c['page']}  "
                  f"(score {c['score']:.3f}  |  "
                  f"{c.get('n_tables',0)} table(s)  "
                  f"{c.get('n_figures',0)} figure(s))")


def cmd_eval(args):
    from retrieval  import ColPaliRetriever
    from evaluation import run_evaluation_suite

    retriever = ColPaliRetriever(args.index_dir)
    results   = run_evaluation_suite(retriever, top_k=args.top_k)

    print("\n📊 Evaluation Results")
    print("=" * 90)
    for r in results:
        print(
            f"[{r['modality']:10s}] {r['query'][:52]:<52} "
            f"→ {r['top_doc'][:28]:<28} p.{r['top_page']:<4} "
            f"score={r['top_score']:.3f}  {r['latency_ms']:.0f}ms"
        )

    avg_lat   = sum(r["latency_ms"] for r in results) / len(results)
    avg_score = sum(r["top_score"]  for r in results) / len(results)
    print(f"\nAverage latency: {avg_lat:.0f} ms  |  Average top-1 score: {avg_score:.4f}")


# ── Argument parser ───────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description="ColPali Multi-Modal RAG – DSAI 413",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--index-dir", default="colpali_index")

    subs = p.add_subparsers(dest="command", required=True)

    subs.add_parser("download", help="Download 10 arXiv demo papers")

    pi = subs.add_parser("index", help="Build ColPali index")
    pi.add_argument("--pdf-dir", default="pdfs")

    pq = subs.add_parser("query", help="Single question")
    pq.add_argument("query")
    pq.add_argument("--top-k",      type=int,  default=3)
    pq.add_argument("--no-generate", action="store_true")
    pq.add_argument("--verbose",     action="store_true")

    pc = subs.add_parser("chat", help="Interactive chat")
    pc.add_argument("--top-k", type=int, default=3)

    pe = subs.add_parser("eval", help="Run evaluation suite")
    pe.add_argument("--top-k", type=int, default=3)

    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    {
        "download": cmd_download,
        "index":    cmd_index,
        "query":    cmd_query,
        "chat":     cmd_chat,
        "eval":     cmd_eval,
    }[args.command](args)
