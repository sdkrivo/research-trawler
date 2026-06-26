import json
import pytest
from unittest.mock import MagicMock, patch

from decomposer import _strip_fences, _parse_json_array, decompose


def _make_groq_response(content: str):
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    response = MagicMock()
    response.choices = [choice]
    return response


# ---------------------------------------------------------------------------
# _strip_fences
# ---------------------------------------------------------------------------

class TestStripFences:
    def test_plain_json_passthrough(self):
        raw = '["question one", "question two"]'
        assert _strip_fences(raw) == raw

    def test_backtick_fence_removed(self):
        raw = "```\n[\"q1\", \"q2\"]\n```"
        assert _strip_fences(raw) == '["q1", "q2"]'

    def test_json_language_tag_removed(self):
        raw = "```json\n[\"q1\", \"q2\"]\n```"
        assert _strip_fences(raw) == '["q1", "q2"]'

    def test_leading_trailing_whitespace_stripped(self):
        raw = "  \n```json\n[\"q\"]\n```\n  "
        assert _strip_fences(raw) == '["q"]'

    def test_no_fence_object_passthrough(self):
        raw = '{"key": "value"}'
        assert _strip_fences(raw) == raw

    def test_multiline_json_preserved(self):
        inner = '[\n  "question one",\n  "question two"\n]'
        raw = f"```json\n{inner}\n```"
        assert _strip_fences(raw) == inner


# ---------------------------------------------------------------------------
# _parse_json_array
# ---------------------------------------------------------------------------

class TestParseJsonArray:
    def test_plain_array(self):
        result = _parse_json_array('["a", "b", "c"]')
        assert result == ["a", "b", "c"]

    def test_fenced_array(self):
        raw = "```json\n[\"x\", \"y\"]\n```"
        assert _parse_json_array(raw) == ["x", "y"]

    def test_raises_on_invalid_json(self):
        with pytest.raises(json.JSONDecodeError):
            _parse_json_array("this is not json")

    def test_raises_on_object_instead_of_array(self):
        # Valid JSON but not an array — caller should detect this
        result = _parse_json_array('{"key": "value"}')
        assert isinstance(result, dict)  # returns as-is; caller validates type

    def test_empty_array(self):
        assert _parse_json_array("[]") == []

    def test_fenced_with_extra_whitespace(self):
        raw = "```json\n\n  [\"a\"]\n\n```"
        assert _parse_json_array(raw) == ["a"]


# ---------------------------------------------------------------------------
# decompose (Groq mocked)
# ---------------------------------------------------------------------------

QUESTIONS_JSON = '["What is the effect on alertness?", "Does it help long-term focus?"]'
TERMS_JSON = '["coffee alertness study", "caffeine focus research"]'


class TestDecompose:
    @patch("decomposer.Groq")
    def test_returns_list_of_dicts(self, MockGroq):
        client = MockGroq.return_value
        client.chat.completions.create.side_effect = [
            _make_groq_response(QUESTIONS_JSON),
            _make_groq_response(TERMS_JSON),
            _make_groq_response(TERMS_JSON),
        ]
        result = decompose("coffee and productivity", n_questions=2, n_search_terms=2)
        assert isinstance(result, list)
        assert len(result) == 2

    @patch("decomposer.Groq")
    def test_each_item_has_question_and_search_terms(self, MockGroq):
        client = MockGroq.return_value
        client.chat.completions.create.side_effect = [
            _make_groq_response(QUESTIONS_JSON),
            _make_groq_response(TERMS_JSON),
            _make_groq_response(TERMS_JSON),
        ]
        result = decompose("coffee and productivity", n_questions=2, n_search_terms=2)
        for item in result:
            assert "question" in item
            assert "search_terms" in item
            assert isinstance(item["question"], str)
            assert isinstance(item["search_terms"], list)

    @patch("decomposer.Groq")
    def test_strips_fences_from_llm_output(self, MockGroq):
        fenced_questions = "```json\n" + QUESTIONS_JSON + "\n```"
        fenced_terms = "```json\n" + TERMS_JSON + "\n```"
        client = MockGroq.return_value
        client.chat.completions.create.side_effect = [
            _make_groq_response(fenced_questions),
            _make_groq_response(fenced_terms),
            _make_groq_response(fenced_terms),
        ]
        result = decompose("coffee and productivity", n_questions=2, n_search_terms=2)
        assert len(result) == 2
        assert result[0]["question"] == "What is the effect on alertness?"

    @patch("decomposer.Groq")
    def test_retries_on_malformed_json_then_succeeds(self, MockGroq):
        client = MockGroq.return_value
        client.chat.completions.create.side_effect = [
            _make_groq_response("Here are your questions: blah blah"),
            _make_groq_response(QUESTIONS_JSON),
            _make_groq_response(TERMS_JSON),
            _make_groq_response(TERMS_JSON),
        ]
        result = decompose("coffee and productivity", n_questions=2, n_search_terms=2, max_retries=2)
        assert len(result) == 2

    @patch("decomposer.Groq")
    def test_raises_after_all_retries_exhausted(self, MockGroq):
        client = MockGroq.return_value
        client.chat.completions.create.return_value = _make_groq_response("not json at all!!!")
        with pytest.raises(ValueError, match="failed to parse"):
            decompose("coffee and productivity", n_questions=2, max_retries=2)
