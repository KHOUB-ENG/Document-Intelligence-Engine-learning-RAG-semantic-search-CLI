"""
cli.py — the command-line interface.

Three commands:

    doc-intel ingest <file>        build a searchable index from a PDF or .txt
    doc-intel ask "<question>"     ask a one-off question
    doc-intel chat                 interactive question loop

Run `doc-intel --help` (or `python run_app.py --help`) for options.
"""

import textwrap

import click

from engine.pipeline import Answer, ask as ask_pipeline, ingest as ingest_pipeline


def _print_answer(answer: Answer, show_sources: bool) -> None:
    """Pretty-print an answer and, optionally, the excerpts it was grounded in."""
    click.echo("\n" + "=" * 60)
    click.echo(answer.text.strip())
    click.echo("=" * 60)

    if show_sources and answer.sources:
        click.echo("\nSources (most relevant first):")
        for i, src in enumerate(answer.sources, start=1):
            preview = textwrap.shorten(" ".join(src.text.split()), width=110, placeholder=" …")
            click.echo(f"  [{i}] similarity {src.score:.2f} — {preview}")


@click.group()
def cli() -> None:
    """A small, from-scratch semantic search + RAG tool for documents."""


@cli.command()
@click.argument("source", type=click.Path(exists=True, dir_okay=False))
@click.option("--name", default="othello_index", show_default=True, help="Name for this index.")
@click.option("--chunk-size", default=1000, show_default=True, help="Characters per chunk.")
@click.option("--overlap", default=100, show_default=True, help="Characters of overlap between chunks.")
def ingest(source: str, name: str, chunk_size: int, overlap: int) -> None:
    """Parse, chunk, embed and store a document as a searchable index."""
    count = ingest_pipeline(source, index_name=name, chunk_size=chunk_size, overlap=overlap)
    if count:
        click.secho(f"✓ Indexed {count} chunks into '{name}'.", fg="green")
    else:
        click.secho("✗ Ingestion failed — see the log above.", fg="red")


@cli.command()
@click.argument("question")
@click.option("--name", default="othello_index", show_default=True, help="Index to search.")
@click.option("--top-k", default=5, show_default=True, help="How many chunks to retrieve.")
@click.option("--show-sources/--no-sources", default=True, help="Show the excerpts used.")
def ask(question: str, name: str, top_k: int, show_sources: bool) -> None:
    """Ask a single question against an index."""
    answer = ask_pipeline(question, index_name=name, top_k=top_k)
    _print_answer(answer, show_sources)


@cli.command()
@click.option("--name", default="othello_index", show_default=True, help="Index to search.")
@click.option("--top-k", default=5, show_default=True, help="How many chunks to retrieve.")
def chat(name: str, top_k: int) -> None:
    """Start an interactive question loop (type 'exit' to quit)."""
    click.secho("\nDocument Intelligence Engine — interactive mode", fg="cyan")
    click.echo("Ask a question, or type 'exit' to quit.")
    while True:
        question = click.prompt("\n[?]", prompt_suffix=" ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            click.echo("Goodbye!")
            break
        if not question:
            continue
        answer = ask_pipeline(question, index_name=name, top_k=top_k)
        _print_answer(answer, show_sources=True)


if __name__ == "__main__":
    cli()
