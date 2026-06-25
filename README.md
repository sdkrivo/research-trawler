# ResearchTrawler

A CLI research automation pipeline. Give it a sentence; it returns a cited, structured research report.

```bash
python researchtrawler.py "The long-term neurological effects of ultraprocessed food consumption"
```

It decomposes the topic into research questions, generates search queries, scrapes sources, summarizes with a local LLM, and persists everything to a local SQLite database — no paid APIs required.

---

## How it works

```
sentence → questions → search queries → scrape URLs → LLM summaries → JSON + SQLite
```

1. **Decomposer** — LLM breaks the sentence into N research questions, then generates search terms for each
2. **Searcher** — DuckDuckGo (or Brave Search) fetches source URLs
3. **Scraper** — `trafilatura` extracts clean article text (async, up to 5 concurrent)
4. **Summarizer** — Local LLM produces a cited JSON summary per article
5. **Store** — Everything persisted to SQLite via `dataset`

---

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com) running locally with a pulled model

```bash
# Install Ollama, then pull a model
ollama pull mistral
```

---

## Installation

```bash
git clone https://github.com/yourname/researchtrawler
cd researchtrawler
pip install -r requirements.txt
```

Optional — Brave Search API for more reliable results (free tier: 2000 req/month):

```bash
cp .env.example .env
# Add: BRAVE_API_KEY=your_key_here
```

---

## Usage

```bash
# Basic run
python researchtrawler.py "Effects of sleep deprivation on immune response"

# Full options
python researchtrawler.py "Effects of sleep deprivation on immune response" \
  --questions 5      \   # number of research questions (default: 4)
  --results 8        \   # search results per query (default: 5)
  --model mistral    \   # Ollama model (default: mistral)
  --output out.json  \   # write JSON to file instead of stdout
  --db research.db   \   # SQLite path (default: ./research.db)
  --verbose          \   # print progress to stderr
  --dry-run              # decompose only, skip scraping
```

### Dry run (no scraping, good for testing)

```bash
python researchtrawler.py "coffee and productivity" --dry-run --verbose
```

---

## Output

```json
{
  "input_sentence": "...",
  "run_id": 1,
  "model_used": "mistral",
  "total_sources": 18,
  "run_seconds": 47.3,
  "timestamp": "2025-06-24T14:32:00Z",
  "questions": [
    {
      "question": "...",
      "search_terms": ["...", "..."],
      "articles": [
        {
          "url": "...",
          "title": "...",
          "domain": "...",
          "source_type": "news|academic|blog|report|unknown",
          "relevance_score": 0.91,
          "summary": "...",
          "key_points": ["...", "..."],
          "cited_claims": [{"claim": "...", "evidence": "..."}]
        }
      ]
    }
  ]
}
```

See [`examples/sample_output.json`](examples/sample_output.json) for a full example.

---

## Configuration

Defaults live in [`config.toml`](config.toml):

```toml
[llm]
model = "mistral"
base_url = "http://localhost:11434"
temperature = 0.2

[pipeline]
n_questions = 4
n_results_per_query = 5

[scraper]
timeout_seconds = 10
request_delay_seconds = 1.5
respect_robots_txt = true
```

---

## Hardware

Designed for a machine with a discrete GPU and 16GB+ RAM. Tested on ASUS ROG Zephyrus G14 (2024) with RTX 4060/4070 + Ollama CUDA. Mistral 7B Q4 fits entirely in 8GB VRAM at ~45 tok/s.

| Model | VRAM | Speed |
|---|---|---|
| Mistral 7B Q4 | ~4.5GB | ~45 tok/s |
| Llama 3.1 8B Q4 | ~5GB | ~40 tok/s |
| Phi-3 Mini 3.8B | ~2.5GB | ~80 tok/s |

---

## Status

**Work in progress — Phase 1 (v0.1)**

- [x] CLI entry point (`typer` + `rich`)
- [x] Decomposer — sentence → questions → search terms
- [x] Searcher — DuckDuckGo with robots.txt + rate limiting
- [x] Scraper — `trafilatura` + `newspaper4k` fallback, async/concurrent
- [ ] Summarizer — LLM summarization with citations
- [ ] Store — SQLite persistence
- [ ] Full pipeline wired end-to-end

---

## Development notes

- Run `ollama serve` before starting a session
- Use `--db ./test.db` during development to keep test data separate
- `--dry-run` tests decomposition without burning scrape budget
- Switch to `--model phi3` for faster iteration during development
