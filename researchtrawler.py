import asyncio
import json
import sys
import time
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="newspaper")
import toml
import typer
from dotenv import load_dotenv
load_dotenv()
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table

import decomposer
import searcher
import scraper
import summarizer
import store

app = typer.Typer(add_completion=False)
console = Console(stderr=True)   # progress/status → stderr; JSON output → stdout

CONFIG_PATH = Path(__file__).parent / "config.toml"


def load_config() -> dict:
    if CONFIG_PATH.exists():
        return toml.load(CONFIG_PATH)
    return {}


def _print_header(sentence, model, n_questions, n_results, db, output, dry_run, no_robots):
    console.print(Panel.fit("[bold cyan]ResearchTrawler[/bold cyan]", subtitle="v0.1"))
    t = Table(show_header=False, box=None, padding=(0, 2))
    t.add_row("[bold]Topic[/bold]",          sentence)
    t.add_row("[bold]Model[/bold]",          model)
    t.add_row("[bold]Questions[/bold]",      str(n_questions))
    t.add_row("[bold]Results/query[/bold]",  str(n_results))
    t.add_row("[bold]Database[/bold]",       str(db))
    t.add_row("[bold]Output[/bold]",         str(output) if output else "stdout")
    t.add_row("[bold]Dry run[/bold]",        str(dry_run))
    t.add_row("[bold]Robots.txt[/bold]",     "disabled" if no_robots else "enabled")
    console.print(t)
    console.print()


@app.command()
def main(
    sentence: str = typer.Argument(..., help="Research topic as a natural-language sentence"),
    questions: int = typer.Option(None, "--questions", help="Number of questions to generate"),
    results: int = typer.Option(None, "--results", help="Search results per query"),
    model: str = typer.Option(None, "--model", help="Ollama model name"),
    output: Optional[Path] = typer.Option(None, "--output", help="Write JSON output to file instead of stdout"),
    db: Path = typer.Option(None, "--db", help="SQLite database path"),
    no_robots: bool = typer.Option(False, "--no-robots", help="Disable robots.txt checking"),
    verbose: bool = typer.Option(False, "--verbose", help="Print pipeline progress to stderr"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Run decomposition only, skip scraping"),
):
    cfg = load_config()
    llm_cfg = cfg.get("llm", {})
    pipeline_cfg = cfg.get("pipeline", {})
    scraper_cfg = cfg.get("scraper", {})

    if questions is None:
        questions = pipeline_cfg.get("n_questions", 4)
    if results is None:
        results = pipeline_cfg.get("n_results_per_query", 5)
    if model is None:
        model = llm_cfg.get("model", "mistral")
    if db is None:
        db = Path(cfg.get("storage", {}).get("db_path", "./research.db"))

    temperature = llm_cfg.get("temperature", 0.2)
    max_retries = llm_cfg.get("max_retries", 2)
    n_terms     = pipeline_cfg.get("n_search_terms", 2)
    timeout     = scraper_cfg.get("timeout_seconds", 10)
    delay       = scraper_cfg.get("request_delay_seconds", 1.5)
    respect_robots = not no_robots

    _print_header(sentence, model, questions, results, db, output, dry_run, no_robots)

    t_start = time.monotonic()

    # ------------------------------------------------------------------ #
    # Stage 1 — Decompose                                                  #
    # ------------------------------------------------------------------ #
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as prog:
        task = prog.add_task("[cyan]Decomposing topic into questions…", total=None)
        try:
            decomposed = decomposer.decompose(
                sentence,
                n_questions=questions,
                n_search_terms=n_terms,
                model=model,
                temperature=temperature,
                max_retries=max_retries,
            )
        except Exception as exc:
            prog.stop()
            console.print(f"[red]Decomposer failed:[/red] {exc}")
            raise typer.Exit(1)
        prog.update(task, description=f"[green]✓[/green] {len(decomposed)} questions generated")

    if verbose:
        for i, item in enumerate(decomposed, 1):
            console.print(f"  [bold]{i}.[/bold] {item['question']}")
            for term in item["search_terms"]:
                console.print(f"       [dim]→ {term}[/dim]")
        console.print()

    # --dry-run exits here
    if dry_run:
        dry_output = {
            "input_sentence": sentence,
            "questions": decomposed,
        }
        _emit(json.dumps(dry_output, indent=2), output)
        return

    # ------------------------------------------------------------------ #
    # Stage 2 — Persist run + search                                       #
    # ------------------------------------------------------------------ #
    question_strings = [d["question"] for d in decomposed]
    run_id = store.save_run(sentence, question_strings, model, str(db))

    all_urls: dict[str, list[dict]] = {}   # question → search results
    all_search_queries: list[tuple] = []   # (question, query, backend, n)

    with Progress(SpinnerColumn(), TextColumn("{task.description}"),
                  BarColumn(), TaskProgressColumn(), console=console) as prog:
        task = prog.add_task("[cyan]Searching…", total=len(decomposed))
        for item in decomposed:
            q = item["question"]
            urls_for_q: list[dict] = []
            for term in item["search_terms"]:
                try:
                    hits = searcher.search(
                        term,
                        n_results=results,
                        delay=delay,
                        respect_robots=respect_robots,
                    )
                except Exception:
                    hits = []
                urls_for_q.extend(hits)
                all_search_queries.append((q, term, "duckduckgo", len(hits)))

            # Deduplicate URLs within this question
            seen: set[str] = set()
            deduped = []
            for h in urls_for_q:
                if h["url"] not in seen:
                    seen.add(h["url"])
                    deduped.append(h)
            all_urls[q] = deduped[:results]
            prog.advance(task)

    for q, term, backend, n in all_search_queries:
        store.save_query(run_id, q, term, backend, n, str(db))

    total_urls = sum(len(v) for v in all_urls.values())
    if verbose:
        console.print(f"  Found [bold]{total_urls}[/bold] unique URLs across all questions\n")

    # ------------------------------------------------------------------ #
    # Stage 3 — Scrape (async, concurrent)                                 #
    # ------------------------------------------------------------------ #
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as prog:
        task = prog.add_task(f"[cyan]Scraping {total_urls} URLs…", total=None)
        flat_urls = [h["url"] for q_hits in all_urls.values() for h in q_hits]
        scraped_list = asyncio.run(scraper.scrape_many(flat_urls, timeout=timeout))
        prog.update(task, description=f"[green]✓[/green] Scraped {len(scraped_list)} pages")

    # Map url → scraped result for easy lookup
    scraped_by_url: dict[str, dict] = {r["url"]: r for r in scraped_list}

    # Persist articles and build article_id lookup
    article_ids: dict[str, int] = {}
    for r in scraped_list:
        art_id = store.save_article(run_id, r, str(db))
        article_ids[r["url"]] = art_id

    ok_count = sum(1 for r in scraped_list if r["fetch_ok"])
    if verbose:
        console.print(f"  [bold]{ok_count}/{len(scraped_list)}[/bold] pages extracted successfully\n")

    # ------------------------------------------------------------------ #
    # Stage 4 — Summarize                                                  #
    # ------------------------------------------------------------------ #
    summaries_to_store: list[tuple] = []   # (article_id, question, summary)

    with Progress(SpinnerColumn(), TextColumn("{task.description}"),
                  BarColumn(), TaskProgressColumn(), console=console) as prog:
        task = prog.add_task("[cyan]Summarizing…", total=total_urls)
        for item in decomposed:
            q = item["question"]
            for hit in all_urls[q]:
                url = hit["url"]
                result = scraped_by_url.get(url, {})

                # If scrape failed, use search snippet as a stand-in
                if not result.get("fetch_ok"):
                    result = {
                        "url": url,
                        "title": hit.get("title", ""),
                        "domain": urlparse(url).netloc.lstrip("www."),
                        "text": hit.get("snippet", ""),
                        "word_count": len(hit.get("snippet", "").split()),
                        "fetch_ok": False,
                    }

                try:
                    summary = summarizer.summarize(
                        result, q,
                        model=model,
                        temperature=temperature,
                        max_retries=max_retries,
                    )
                    art_id = article_ids.get(url)
                    if art_id:
                        summaries_to_store.append((art_id, q, summary))
                except Exception as exc:
                    if verbose:
                        console.print(f"  [yellow]⚠ summarizer skipped {url}: {exc}[/yellow]")
                prog.advance(task)

    for art_id, q, summ in summaries_to_store:
        store.save_summary(art_id, q, summ, model, str(db))

    # ------------------------------------------------------------------ #
    # Stage 5 — Finalise + output                                          #
    # ------------------------------------------------------------------ #
    run_seconds = time.monotonic() - t_start
    store.update_run_seconds(run_id, run_seconds, str(db))
    store._db_cache.clear()   # release SQLite lock before final read

    final = store.get_run_results(run_id, str(db))
    store._db_cache.clear()

    console.print(
        f"\n[bold green]Done[/bold green] — "
        f"{final.total_sources} sources · "
        f"{run_seconds:.1f}s · "
        f"run_id={run_id}"
    )

    _emit(final.model_dump_json(indent=2), output)


def _emit(text: str, output: Optional[Path]) -> None:
    """Write JSON to stdout or a file."""
    if output:
        output.write_text(text, encoding="utf-8")
        console.print(f"[dim]Output written to {output}[/dim]")
    else:
        sys.stdout.write(text + "\n")


if __name__ == "__main__":
    app()
