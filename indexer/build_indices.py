"""
One-shot index builder.

Loads the corpus, chunks it with each strategy, and builds the Chroma and
BM25 indices. Run once after setup; demos are then instant. Idempotent —
running again rebuilds cleanly.

    uv run python -m indexer.build_indices [--strategy naive|structure_aware|all]
"""

from __future__ import annotations

import argparse
import time

from rich.console import Console

from rag import chunkers, config, loaders, stores

console = Console()

STRATEGIES = ["naive", "structure_aware"]


def _prewarm_cross_encoder() -> None:
    """Instantiate the cross-encoder so its ~80MB download happens here,
    not during the first live demo."""
    from sentence_transformers import CrossEncoder

    console.print(f"Pre-warming cross-encoder [cyan]{config.CROSS_ENCODER_MODEL}[/cyan]…")
    CrossEncoder(config.CROSS_ENCODER_MODEL)


def build(strategy_arg: str = "all") -> None:
    """Build indices for the requested strategy (or all of them)."""
    config.validate()

    strategies = STRATEGIES if strategy_arg == "all" else [strategy_arg]

    console.rule("[bold]Loading corpus")
    docs = loaders.load_all()
    loaders.summarize(docs)

    for strategy in strategies:
        console.rule(f"[bold]Strategy: {strategy}")
        started = time.perf_counter()

        chunks = chunkers.get(strategy)(docs)
        console.print(f"  Chunked → [green]{len(chunks)}[/green] chunks")

        stores.build_chroma(chunks, strategy)
        console.print(f"  Built Chroma collection [cyan]{stores.chroma_collection_name(strategy)}[/cyan]")

        stores.build_bm25(chunks, strategy)
        console.print("  Built BM25 index")

        console.print(f"  Done in [yellow]{time.perf_counter() - started:.1f}s[/yellow]")

    console.rule("[bold]Cross-encoder")
    _prewarm_cross_encoder()

    console.print(f"\n[bold green]Done.[/bold green] Indices in {config.INDEX_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Session 3 RAG indices.")
    parser.add_argument(
        "--strategy",
        choices=[*STRATEGIES, "all"],
        default="all",
        help="Which chunking strategy to index (default: all).",
    )
    build(parser.parse_args().strategy)


if __name__ == "__main__":
    main()
