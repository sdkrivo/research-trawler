import json
import os
import tempfile
import pytest

from models.output import ArticleSummary, CitedClaim
import store


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_db(tmp_path):
    """Yield a fresh temp DB path, then clean up the dataset cache."""
    db_path = str(tmp_path / "test.db")
    yield db_path
    store._db_cache.pop(db_path, None)


def _make_summary(**overrides) -> ArticleSummary:
    defaults = dict(
        url="https://example.com/article",
        title="Test Article",
        domain="example.com",
        source_type="news",
        summary="A concise summary of the article.",
        key_points=["Point A", "Point B"],
        relevance_score=0.87,
        cited_claims=[CitedClaim(claim="Claim X", evidence="Evidence Y")],
    )
    defaults.update(overrides)
    return ArticleSummary(**defaults)


def _make_scraped(**overrides) -> dict:
    defaults = dict(
        url="https://example.com/article",
        title="Test Article",
        domain="example.com",
        author="Jane Doe",
        date="2024-03-01",
        word_count=450,
        text="Article body text " * 50,
        fetch_ok=True,
        source_type="news",
    )
    defaults.update(overrides)
    return defaults


# ---------------------------------------------------------------------------
# save_run / update_run_seconds
# ---------------------------------------------------------------------------

class TestSaveRun:
    def test_returns_integer_run_id(self, tmp_db):
        run_id = store.save_run("test topic", ["q1", "q2"], "mistral", tmp_db)
        assert isinstance(run_id, int)
        assert run_id >= 1

    def test_sequential_runs_get_different_ids(self, tmp_db):
        id1 = store.save_run("topic A", [], "mistral", tmp_db)
        id2 = store.save_run("topic B", [], "mistral", tmp_db)
        assert id1 != id2

    def test_update_run_seconds(self, tmp_db):
        run_id = store.save_run("topic", [], "mistral", tmp_db)
        store.update_run_seconds(run_id, 42.5, tmp_db)
        db = store._get_db(tmp_db)
        row = db["research_runs"].find_one(id=run_id)
        assert abs(float(row["run_seconds"]) - 42.5) < 0.001


# ---------------------------------------------------------------------------
# save_article
# ---------------------------------------------------------------------------

class TestSaveArticle:
    def test_returns_integer_article_id(self, tmp_db):
        run_id = store.save_run("topic", [], "mistral", tmp_db)
        article_id = store.save_article(run_id, _make_scraped(), tmp_db)
        assert isinstance(article_id, int)
        assert article_id >= 1

    def test_article_fields_persisted(self, tmp_db):
        run_id = store.save_run("topic", [], "mistral", tmp_db)
        scraped = _make_scraped(url="https://test.com/page", title="My Title", word_count=999)
        article_id = store.save_article(run_id, scraped, tmp_db)

        db = store._get_db(tmp_db)
        row = db["articles"].find_one(id=article_id)
        assert row["url"] == "https://test.com/page"
        assert row["title"] == "My Title"
        assert row["word_count"] == 999
        assert row["run_id"] == run_id


# ---------------------------------------------------------------------------
# save_summary
# ---------------------------------------------------------------------------

class TestSaveSummary:
    def test_summary_fields_persisted(self, tmp_db):
        run_id = store.save_run("topic", ["What is X?"], "mistral", tmp_db)
        article_id = store.save_article(run_id, _make_scraped(), tmp_db)
        summary = _make_summary(relevance_score=0.75)
        store.save_summary(article_id, "What is X?", summary, "mistral", tmp_db)

        db = store._get_db(tmp_db)
        row = db["summaries"].find_one(article_id=article_id)
        assert row["question"] == "What is X?"
        assert row["summary"] == "A concise summary of the article."
        assert abs(row["relevance_score"] - 0.75) < 0.001

    def test_key_points_round_trip(self, tmp_db):
        run_id = store.save_run("topic", ["q"], "mistral", tmp_db)
        article_id = store.save_article(run_id, _make_scraped(), tmp_db)
        store.save_summary(article_id, "q", _make_summary(), "mistral", tmp_db)

        db = store._get_db(tmp_db)
        row = db["summaries"].find_one(article_id=article_id)
        assert json.loads(row["key_points"]) == ["Point A", "Point B"]

    def test_cited_claims_round_trip(self, tmp_db):
        run_id = store.save_run("topic", ["q"], "mistral", tmp_db)
        article_id = store.save_article(run_id, _make_scraped(), tmp_db)
        store.save_summary(article_id, "q", _make_summary(), "mistral", tmp_db)

        db = store._get_db(tmp_db)
        row = db["summaries"].find_one(article_id=article_id)
        claims = json.loads(row["cited_claims"])
        assert claims[0]["claim"] == "Claim X"
        assert claims[0]["evidence"] == "Evidence Y"


# ---------------------------------------------------------------------------
# save_query
# ---------------------------------------------------------------------------

class TestSaveQuery:
    def test_query_fields_persisted(self, tmp_db):
        run_id = store.save_run("topic", ["q"], "mistral", tmp_db)
        store.save_query(run_id, "q", "caffeine alertness study", "duckduckgo", 5, tmp_db)

        db = store._get_db(tmp_db)
        row = db["search_queries"].find_one(run_id=run_id)
        assert row["query"] == "caffeine alertness study"
        assert row["backend"] == "duckduckgo"
        assert row["result_count"] == 5


# ---------------------------------------------------------------------------
# get_run_results — full round-trip
# ---------------------------------------------------------------------------

class TestGetRunResults:
    def _build_full_run(self, db):
        questions = ["What are the short-term effects?", "What are the long-term effects?"]
        run_id = store.save_run("Effects of coffee", questions, "mistral", db)

        article_id = store.save_article(run_id, _make_scraped(), db)
        store.save_summary(article_id, questions[0], _make_summary(), "mistral", db)
        store.save_query(run_id, questions[0], "coffee short term effects", "duckduckgo", 3, db)
        store.save_query(run_id, questions[0], "caffeine alertness study", "duckduckgo", 5, db)
        store.update_run_seconds(run_id, 27.3, db)
        return run_id, questions

    def test_returns_research_output_type(self, tmp_db):
        from models.output import ResearchOutput
        run_id, _ = self._build_full_run(tmp_db)
        result = store.get_run_results(run_id, tmp_db)
        assert isinstance(result, ResearchOutput)

    def test_top_level_fields(self, tmp_db):
        run_id, _ = self._build_full_run(tmp_db)
        result = store.get_run_results(run_id, tmp_db)
        assert result.input_sentence == "Effects of coffee"
        assert result.run_id == run_id
        assert result.model_used == "mistral"
        assert abs(result.run_seconds - 27.3) < 0.001

    def test_correct_number_of_questions(self, tmp_db):
        run_id, questions = self._build_full_run(tmp_db)
        result = store.get_run_results(run_id, tmp_db)
        assert len(result.questions) == len(questions)

    def test_question_text_preserved(self, tmp_db):
        run_id, questions = self._build_full_run(tmp_db)
        result = store.get_run_results(run_id, tmp_db)
        assert result.questions[0].question == questions[0]

    def test_search_terms_attached_to_correct_question(self, tmp_db):
        run_id, questions = self._build_full_run(tmp_db)
        result = store.get_run_results(run_id, tmp_db)
        terms = result.questions[0].search_terms
        assert "coffee short term effects" in terms
        assert "caffeine alertness study" in terms

    def test_article_nested_under_question(self, tmp_db):
        run_id, _ = self._build_full_run(tmp_db)
        result = store.get_run_results(run_id, tmp_db)
        assert len(result.questions[0].articles) == 1

    def test_article_fields_correct(self, tmp_db):
        run_id, questions = self._build_full_run(tmp_db)
        result = store.get_run_results(run_id, tmp_db)
        article = result.questions[0].articles[0]
        assert article.url == "https://example.com/article"
        assert article.domain == "example.com"
        assert abs(article.relevance_score - 0.87) < 0.001
        assert article.source_type == "news"

    def test_cited_claims_round_trip(self, tmp_db):
        run_id, _ = self._build_full_run(tmp_db)
        result = store.get_run_results(run_id, tmp_db)
        claims = result.questions[0].articles[0].cited_claims
        assert len(claims) == 1
        assert claims[0].claim == "Claim X"
        assert claims[0].evidence == "Evidence Y"

    def test_total_sources_count(self, tmp_db):
        run_id, _ = self._build_full_run(tmp_db)
        result = store.get_run_results(run_id, tmp_db)
        assert result.total_sources == 1

    def test_raises_on_missing_run_id(self, tmp_db):
        store.save_run("topic", [], "mistral", tmp_db)
        with pytest.raises(ValueError, match="No run found"):
            store.get_run_results(9999, tmp_db)
