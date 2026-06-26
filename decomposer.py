import json
import re
from typing import List
from groq import Groq


def _strip_fences(text: str) -> str:
    """Remove markdown code fences that LLMs sometimes wrap JSON in."""
    text = text.strip()
    # Match ```json ... ``` or ``` ... ```
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if match:
        return match.group(1).strip()
    return text


def _parse_json_array(raw: str) -> list:
    """Strip fences and parse a JSON array from LLM output."""
    cleaned = _strip_fences(raw)
    return json.loads(cleaned)


def _llm_call(model: str, temperature: float, prompt: str) -> str:
    client = Groq()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return response.choices[0].message.content


def decompose(
    sentence: str,
    n_questions: int = 4,
    n_search_terms: int = 2,
    model: str = "llama-3.1-8b-instant",
    temperature: float = 0.2,
    max_retries: int = 2,
) -> List[dict]:
    """
    Stage A: sentence → N research questions
    Stage B: each question → M search terms

    Returns list of dicts: [{"question": str, "search_terms": [str, ...]}, ...]
    """
    questions = _generate_questions(
        sentence, n_questions, model, temperature, max_retries
    )

    results = []
    for question in questions:
        search_terms = _generate_search_terms(
            question, n_search_terms, model, temperature, max_retries
        )
        results.append({"question": question, "search_terms": search_terms})

    return results


def _generate_questions(
    sentence: str,
    n: int,
    model: str,
    temperature: float,
    max_retries: int,
) -> List[str]:
    prompt = (
        f"You are a research assistant. Given a topic sentence, generate {n} distinct,\n"
        f"specific research questions that together would fully explore the subject.\n"
        f"Return ONLY a JSON array of question strings. No preamble.\n\n"
        f'Topic: "{sentence}"'
    )

    for attempt in range(max_retries):
        raw = _llm_call(model, temperature, prompt)
        try:
            questions = _parse_json_array(raw)
            if isinstance(questions, list) and all(isinstance(q, str) for q in questions):
                return questions
        except (json.JSONDecodeError, ValueError):
            if attempt == max_retries - 1:
                raise ValueError(
                    f"Decomposer failed to parse questions after {max_retries} attempts.\n"
                    f"Last raw output:\n{raw}"
                )

    return []


def _generate_search_terms(
    question: str,
    n: int,
    model: str,
    temperature: float,
    max_retries: int,
) -> List[str]:
    prompt = (
        f"Given this research question, generate {n} short, specific web search queries\n"
        f"that would find authoritative sources (academic papers, news, reports).\n"
        f"Return ONLY a JSON array of search strings. No preamble.\n\n"
        f'Question: "{question}"'
    )

    for attempt in range(max_retries):
        raw = _llm_call(model, temperature, prompt)
        try:
            terms = _parse_json_array(raw)
            if isinstance(terms, list) and all(isinstance(t, str) for t in terms):
                return terms
        except (json.JSONDecodeError, ValueError):
            if attempt == max_retries - 1:
                raise ValueError(
                    f"Decomposer failed to parse search terms after {max_retries} attempts.\n"
                    f"Last raw output:\n{raw}"
                )

    return []
