import json
import dataset
from datetime import datetime, timezone
from typing import List
from models.output import ArticleSummary, CitedClaim, QuestionResult, ResearchOutput

_DEFAULT_DB = "./research.db"
_db_cache: dict[str, dataset.Database] = {}


def _get_db(db_path: str = _DEFAULT_DB) -> dataset.Database:
    if db_path not in _db_cache:
        _db_cache[db_path] = dataset.connect(f"sqlite:///{db_path}")
    return _db_cache[db_path]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Write operations
# ---------------------------------------------------------------------------

def save_run(sentence: str, questions: list, model: str, db_path: str = _DEFAULT_DB) -> int:
    """Persist a new research run. Returns the run_id."""
    db = _get_db(db_path)
    return db["research_runs"].insert({
        "created_at": _now(),
        "input": sentence,
        "questions": json.dumps(questions),
        "model_used": model,
        "run_seconds": None,
    })


def update_run_seconds(run_id: int, run_seconds: float, db_path: str = _DEFAULT_DB) -> None:
    db = _get_db(db_path)
    db["research_runs"].update({"id": run_id, "run_seconds": run_seconds}, ["id"])


def save_article(run_id: int, scraped: dict, db_path: str = _DEFAULT_DB) -> int:
    """Persist a scraped article. Returns the article_id."""
    db = _get_db(db_path)
    return db["articles"].insert({
        "run_id": run_id,
        "url": scraped.get("url", ""),
        "domain": scraped.get("domain", ""),
        "title": scraped.get("title", ""),
        "author": scraped.get("author"),
        "published_at": scraped.get("date"),
        "word_count": scraped.get("word_count", 0),
        "raw_text": scraped.get("text", ""),
        "fetch_ok": scraped.get("fetch_ok", False),
        "scraped_at": _now(),
        "source_type": scraped.get("source_type", "unknown"),
    })


def save_summary(
    article_id: int,
    question: str,
    summary: ArticleSummary,
    model: str,
    db_path: str = _DEFAULT_DB,
) -> None:
    """Persist an ArticleSummary for a given article + question."""
    db = _get_db(db_path)
    db["summaries"].insert({
        "article_id": article_id,
        "question": question,
        "summary": summary.summary,
        "key_points": json.dumps(summary.key_points),
        "relevance_score": summary.relevance_score,
        "cited_claims": json.dumps([c.model_dump() for c in summary.cited_claims]),
        "model_used": model,
        "created_at": _now(),
    })


def save_query(
    run_id: int,
    question: str,
    query: str,
    backend: str,
    result_count: int,
    db_path: str = _DEFAULT_DB,
) -> None:
    """Persist a single search query and its result count."""
    db = _get_db(db_path)
    db["search_queries"].insert({
        "run_id": run_id,
        "question": question,
        "query": query,
        "backend": backend,
        "result_count": result_count,
        "created_at": _now(),
    })


# ---------------------------------------------------------------------------
# Read operations
# ---------------------------------------------------------------------------

def get_run_results(run_id: int, db_path: str = _DEFAULT_DB) -> ResearchOutput:
    """Reconstruct a fully nested ResearchOutput for a completed run."""
    db = _get_db(db_path)

    run = db["research_runs"].find_one(id=run_id)
    if not run:
        raise ValueError(f"No run found with id={run_id}")

    raw_questions: List[str] = json.loads(run["questions"] or "[]")

    articles_by_question: dict[str, List[ArticleSummary]] = {}
    search_terms_by_question: dict[str, List[str]] = {}

    # Gather search terms per question from search_queries table
    for row in db["search_queries"].find(run_id=run_id):
        q = row["question"]
        search_terms_by_question.setdefault(q, [])
        if row["query"] not in search_terms_by_question[q]:
            search_terms_by_question[q].append(row["query"])

    # Gather summaries per question via articles → summaries join
    for article_row in db["articles"].find(run_id=run_id):
        for summary_row in db["summaries"].find(article_id=article_row["id"]):
            q = summary_row["question"]
            articles_by_question.setdefault(q, [])

            cited_claims = [
                CitedClaim(**c)
                for c in json.loads(summary_row["cited_claims"] or "[]")
            ]
            articles_by_question[q].append(ArticleSummary(
                url=article_row["url"],
                title=article_row["title"] or "",
                domain=article_row["domain"] or "",
                source_type=summary_row.get("source_type") or article_row.get("source_type") or "unknown",
                summary=summary_row["summary"] or "",
                key_points=json.loads(summary_row["key_points"] or "[]"),
                relevance_score=float(summary_row["relevance_score"] or 0.0),
                cited_claims=cited_claims,
            ))

    question_results: List[QuestionResult] = []
    for q in raw_questions:
        question_results.append(QuestionResult(
            question=q,
            search_terms=search_terms_by_question.get(q, []),
            articles=articles_by_question.get(q, []),
        ))

    total_sources = sum(len(qr.articles) for qr in question_results)

    return ResearchOutput(
        input_sentence=run["input"],
        run_id=run_id,
        model_used=run["model_used"] or "",
        questions=question_results,
        total_sources=total_sources,
        run_seconds=float(run["run_seconds"] or 0.0),
        timestamp=run["created_at"] or _now(),
    )
