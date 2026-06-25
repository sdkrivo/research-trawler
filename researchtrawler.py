import typer
import toml
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

app = typer.Typer(add_completion=False)
console = Console()

CONFIG_PATH = Path(__file__).parent / "config.toml"


def load_config() -> dict:
    if CONFIG_PATH.exists():
        return toml.load(CONFIG_PATH)
    return {}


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

    # Apply config defaults for any unset flags
    if questions is None:
        questions = cfg.get("pipeline", {}).get("n_questions", 4)
    if results is None:
        results = cfg.get("pipeline", {}).get("n_results_per_query", 5)
    if model is None:
        model = cfg.get("llm", {}).get("model", "mistral")
    if db is None:
        db = Path(cfg.get("storage", {}).get("db_path", "./research.db"))

    console.print(Panel.fit("[bold cyan]ResearchTrawler[/bold cyan]", subtitle="v0.1"))

    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_row("[bold]Topic[/bold]", sentence)
    table.add_row("[bold]Model[/bold]", model)
    table.add_row("[bold]Questions[/bold]", str(questions))
    table.add_row("[bold]Results/query[/bold]", str(results))
    table.add_row("[bold]Database[/bold]", str(db))
    table.add_row("[bold]Output[/bold]", str(output) if output else "stdout")
    table.add_row("[bold]Dry run[/bold]", str(dry_run))
    table.add_row("[bold]Robots.txt[/bold]", "disabled" if no_robots else "enabled")
    table.add_row("[bold]Verbose[/bold]", str(verbose))
    console.print(table)

    console.print("\n[green]Pipeline starting...[/green]\n")


if __name__ == "__main__":
    app()
