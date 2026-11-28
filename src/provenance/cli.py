"""Command line entry point.

    provenance ingest data/pdfs --out indexes/tfidf --embedder tfidf
    provenance search indexes/tfidf "What was total revenue in FY25?"
    provenance eval   indexes/tfidf data/golden/golden.jsonl --show-misses
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import click

from .evaluate import evaluate, load_golden
from .pipeline import ingest_folder, load_index


@click.group()
def cli() -> None:
    """Document Q&A with RAG, evaluation-first."""


@cli.command()
@click.argument("pdf_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--out", required=True, type=click.Path(), help="Folder to write the index to")
@click.option("--embedder", default="tfidf", type=click.Choice(["tfidf", "qwen"]))
@click.option("--parser", default="pdfplumber", type=click.Choice(["pdfplumber", "docling"]))
@click.option("--max-words", default=200, show_default=True)
@click.option("--overlap-words", default=40, show_default=True)
def ingest(pdf_dir, out, embedder, parser, max_words, overlap_words):
    """Parse, chunk and embed every PDF in PDF_DIR."""
    t0 = time.perf_counter()
    index = ingest_folder(pdf_dir, out, embedder, parser, max_words, overlap_words)
    click.echo(f"Indexed {len(index.store.chunks)} chunks in {time.perf_counter() - t0:.1f}s -> {out}")


@cli.command()
@click.argument("index_dir", type=click.Path(exists=True, file_okay=False))
@click.argument("query")
@click.option("-k", default=5, show_default=True)
def search(index_dir, query, k):
    """Show the top-k chunks for QUERY."""
    index = load_index(index_dir)
    for rank, hit in enumerate(index.search(query, k=k), start=1):
        preview = hit.chunk.text[:160].replace("\n", " ")
        click.echo(f"{rank}. [{hit.score:.3f}] {hit.chunk.doc_id} p{hit.chunk.page}: {preview}...")


@cli.command(name="eval")
@click.argument("index_dir", type=click.Path(exists=True, file_okay=False))
@click.argument("golden_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--show-misses", is_flag=True, help="List questions where retrieval missed")
@click.option("--save", type=click.Path(), help="Write the full report as JSON")
def eval_cmd(index_dir, golden_path, show_misses, save):
    """Score retrieval against a golden set."""
    index = load_index(index_dir)
    golden = load_golden(golden_path)
    report = evaluate(index.search, golden)
    click.echo(report.summary())
    if show_misses:
        for row in report.per_question:
            if row["rank"] is None:
                click.echo(f"  MISS {row['id']}: {row['question']}  (want {row['expected']}, got {row['top1']})")
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        Path(save).write_text(
            json.dumps(
                {"index": index_dir, "summary": report.summary(), "recall": report.recall,
                 "mrr": report.mrr, "per_question": report.per_question},
                indent=2,
            )
        )


if __name__ == "__main__":
    cli()
