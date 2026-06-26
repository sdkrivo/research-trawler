import json
import re
from groq import Groq
from models.output import ArticleSummary, CitedClaim

MAX_WORDS = 3000
HEAD_WORDS = 1000
TAIL_WORDS = 500

VALID_SOURCE_TYPES = {"academic", "news", "blog", "report", "social", "unknown"}

PROMPT_TEMPLATE = """\
You are a research summarizer. Read the article below and produce a structured
summary that directly addresses the research question.

Research question: "{question}"
Source URL: "{url}"
Source title: "{title}"
Article text (truncated to 3000 words):
---
{text}
---

Return ONLY valid JSON with this exact structure:
{{
  "summary": "3-5 sentence summary directly answering the question",
  "key_points": ["point 1", "point 2", "point 3"],
  "relevance_score": 0.0-1.0,
  "source_type": "academic|news|blog|report|social|unknown",
  "cited_claims": [
    {{"claim": "...", "evidence": "brief quote or paraphrase from article"}}
  ]
}}"""


def _truncate(text: str, question: str, max_words: int = MAX_WORDS) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text

    # Extract paragraphs containing question keywords for middle content
    keywords = {w.lower() for w in question.split() if len(w) > 4}
    paragraphs = text.split("\n")
    keyword_paragraphs = [
        p for p in paragraphs
        if any(kw in p.lower() for kw in keywords)
    ]

    head = " ".join(words[:HEAD_WORDS])
    tail = " ".join(words[-TAIL_WORDS:])
    middle = " ".join(" ".join(keyword_paragraphs).split()[:max_words - HEAD_WORDS - TAIL_WORDS])

    parts = [head]
    if middle.strip():
        parts.append(middle)
    parts.append(tail)
    return "\n\n".join(parts)


def _strip_fences(text: str) -> str:
    text = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if match:
        return match.group(1).strip()
    return text


def _parse_response(raw: str, article: dict) -> ArticleSummary:
    data = json.loads(_strip_fences(raw))

    source_type = data.get("source_type", "unknown")
    if source_type not in VALID_SOURCE_TYPES:
        source_type = "unknown"

    relevance = float(data.get("relevance_score", 0.0))
    relevance = max(0.0, min(1.0, relevance))

    cited_claims = [
        CitedClaim(claim=c.get("claim", ""), evidence=c.get("evidence", ""))
        for c in data.get("cited_claims", [])
        if isinstance(c, dict)
    ]

    return ArticleSummary(
        url=article["url"],
        title=article.get("title") or "",
        domain=article.get("domain") or "",
        source_type=source_type,
        summary=data.get("summary", ""),
        key_points=data.get("key_points", []),
        relevance_score=relevance,
        cited_claims=cited_claims,
    )


def summarize(
    article: dict,
    question: str,
    model: str = "llama-3.1-8b-instant",
    temperature: float = 0.2,
    max_retries: int = 2,
) -> ArticleSummary:
    """
    Summarize a scraped article dict against a research question.
    Returns a validated ArticleSummary Pydantic model.
    """
    text = article.get("text") or ""
    truncated = _truncate(text, question)

    prompt = PROMPT_TEMPLATE.format(
        question=question,
        url=article.get("url", ""),
        title=article.get("title") or "",
        text=truncated,
    )

    client = Groq()
    last_error: Exception | None = None

    for attempt in range(max_retries):
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        raw = response.choices[0].message.content

        try:
            return _parse_response(raw, article)
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            last_error = e
            if attempt == max_retries - 1:
                break

    raise ValueError(
        f"summarizer failed to parse LLM response after {max_retries} attempts "
        f"(last error: {last_error})"
    )
