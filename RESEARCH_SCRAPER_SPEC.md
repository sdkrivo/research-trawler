# ResearchTrawler — Project Specification
### A CLI Research Automation Pipeline for Humans and AI Agents

---

## Overview

`researchtrawler` is a command-line tool that takes a single natural-language sentence as input and autonomously executes a full research pipeline: decomposing the topic into structured questions, generating targeted search terms, scraping and extracting source content, summarizing with citations using a local LLM, and persisting everything to a local database.

Designed to be called by a human, a script, or an AI agent in an agentic loop.

```bash
python researchtrawler.py "The long-term neurological effects of ultraprocessed food consumption"
```

---

## Goals

- Zero-cost to run (no paid APIs required)
- Fully local LLM inference via Ollama
- Structured, machine-readable output (JSON + SQLite)
- Modular — each stage is independently swappable
- Respectful of `robots.txt` and rate limits
- GitHub-publishable from day one

---

## Hardware Target — ASUS ROG Zephyrus G14 (2024)

The spec is written with this machine as the baseline:

| Component | Spec | Relevance |
|---|---|---|
| CPU | AMD Ryzen 9 8945HS (8c/16t, 5.2GHz) | Runs Ollama CPU inference, async scraping |
| GPU | RTX 4060/4070 Laptop, 8GB GDDR6, 90W | **GPU-accelerated Ollama** — critical for LLM speed |
| RAM | 16–32GB LPDDR5X (soldered) | 16GB is the floor; 32GB strongly preferred |
| Storage | 1TB NVMe PCIe Gen 4 | SQLite DB + scraped content |
| NPU | AMD XDNA, 16 TOPS | Not used in v1, potential future Whisper/OCR path |

### LLM Performance Expectations on G14

With Ollama + CUDA (RTX 4060/4070 at 90W):

| Model | VRAM Usage | Speed | Recommendation |
|---|---|---|---|
| Mistral 7B Q4 | ~4.5GB | ~45 tok/s | ✅ Primary choice |
| Llama 3.1 8B Q4 | ~5GB | ~40 tok/s | ✅ Good alternative |
| Phi-3 Mini 3.8B | ~2.5GB | ~80 tok/s | ✅ Fast, weaker reasoning |
| Mixtral 8x7B Q3 | ~18GB | CPU only | ❌ Too large for 8GB VRAM |

**Verdict:** The G14 is an excellent host for this project. Mistral 7B at Q4 quantization will fit entirely in VRAM on either GPU config, giving fast inference. The 32GB RAM config removes any headroom concerns for concurrent scraping + LLM calls. **This machine will run the full pipeline comfortably.**

---

## Architecture

```
CLI Input (sentence)
      │
      ▼
┌─────────────────┐
│   Decomposer    │  LLM: sentence → 3–5 research questions
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Query Builder  │  LLM: each question → 2–3 search terms
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    Searcher     │  DuckDuckGo / Brave Search API → list of URLs
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    Scraper      │  trafilatura → clean article text per URL
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Summarizer    │  LLM: text → cited summary + metadata JSON
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│     Store       │  SQLite via dataset → persist all artifacts
└─────────────────┘
         │
         ▼
   stdout (human) or JSON file (agent)
```

---

## Module Specifications

### 1. `cli.py` — Entry Point

**Responsibilities:**
- Accept positional argument: the research sentence
- Accept optional flags (see below)
- Wire together all pipeline stages
- Output final JSON to stdout or `--output` path

**Flags:**
```
researchtrawler.py "<sentence>"
  --questions INT        Number of questions to generate (default: 4)
  --results INT          Search results per query (default: 5)
  --model TEXT           Ollama model name (default: mistral)
  --output PATH          Write JSON output to file instead of stdout
  --db PATH              SQLite database path (default: ./research.db)
  --no-robots            Disable robots.txt checking (use carefully)
  --verbose              Print pipeline progress to stderr
  --dry-run              Run decomposition only, skip scraping
```

**Example:**
```bash
python researchtrawler.py "Effects of sleep deprivation on immune response" \
  --questions 5 --results 8 --model mistral --output ./results.json --verbose
```

---

### 2. `decomposer.py` — Question + Query Generation

**Input:** Raw sentence (string)

**Stage A — Sentence → Questions**

Prompt template:
```
You are a research assistant. Given a topic sentence, generate {n} distinct,
specific research questions that together would fully explore the subject.
Return ONLY a JSON array of question strings. No preamble.

Topic: "{sentence}"
```

**Stage B — Questions → Search Terms**

For each question, prompt:
```
Given this research question, generate {n} short, specific web search queries
that would find authoritative sources (academic papers, news, reports).
Return ONLY a JSON array of search strings. No preamble.

Question: "{question}"
```

**Output:** `List[dict]` — each with `question` and `search_terms` keys

**Error handling:** Retry once on malformed JSON; fall back to regex extraction if LLM wraps output in markdown fences.

---

### 3. `searcher.py` — Search API Abstraction

**Backends (in priority order):**

1. `duckduckgo-search` Python library — no API key, rate-limited but free
2. Brave Search API — free tier (2000 req/month), more reliable
3. SerpAPI — paid fallback, for power users

**Interface:**
```python
def search(query: str, n_results: int = 5) -> List[dict]:
    # Returns: [{"title": ..., "url": ..., "snippet": ...}, ...]
```

**Politeness:**
- 1–2 second delay between requests (configurable)
- Respect `robots.txt` via `urllib.robotparser`
- User-Agent: `"ResearchTrawler/0.1 (research automation; contact: your@email.com)"`

---

### 4. `scraper.py` — Content Extraction

**Primary tool:** `trafilatura` — best-in-class article extraction, handles paywalls gracefully (extracts what's available), respects metadata.

**Fallback:** `newspaper3k` for sites where trafilatura returns empty.

**Interface:**
```python
def scrape(url: str) -> dict:
    # Returns:
    # {
    #   "url": str,
    #   "title": str,
    #   "text": str,          # clean extracted body
    #   "author": str | None,
    #   "date": str | None,
    #   "domain": str,
    #   "word_count": int,
    #   "fetch_ok": bool
    # }
```

**Handling failures:**
- Timeout: 10 seconds per URL
- If text < 100 words: mark `fetch_ok = False`, store snippet from search result
- JS-heavy pages: optional `playwright` flag (`--use-browser`) for v1.1

---

### 5. `summarizer.py` — LLM Summarization + Citation

**Input:** Scraped article dict + original question

**Prompt template:**
```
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
{
  "summary": "3-5 sentence summary directly answering the question",
  "key_points": ["point 1", "point 2", "point 3"],
  "relevance_score": 0.0-1.0,
  "source_type": "academic|news|blog|report|social|unknown",
  "cited_claims": [
    {"claim": "...", "evidence": "brief quote or paraphrase from article"}
  ]
}
```

**Context management:**
- Truncate article text to 3000 words before sending to LLM
- Use `tiktoken` to estimate token count if needed
- For very long articles: extract first 1000 + last 500 words + any paragraph containing the question's keywords

---

### 6. `store.py` — Database Persistence

**Backend:** SQLite via `dataset` library (zero-config, dict-based inserts)

**Schema:**

```sql
-- research_runs
id          INTEGER PRIMARY KEY
created_at  TIMESTAMP
input       TEXT        -- original sentence
questions   JSON        -- generated questions array
model_used  TEXT
run_seconds FLOAT

-- articles
id            INTEGER PRIMARY KEY
run_id        INTEGER   -- FK to research_runs
url           TEXT
domain        TEXT
title         TEXT
author        TEXT
published_at  TEXT
word_count    INTEGER
raw_text      TEXT      -- full extracted content
fetch_ok      BOOLEAN
scraped_at    TIMESTAMP
source_type   TEXT      -- academic/news/blog/report/social/unknown

-- summaries
id              INTEGER PRIMARY KEY
article_id      INTEGER   -- FK to articles
question        TEXT
summary         TEXT
key_points      JSON
relevance_score FLOAT
cited_claims    JSON
model_used      TEXT
created_at      TIMESTAMP

-- search_queries
id         INTEGER PRIMARY KEY
run_id     INTEGER
question   TEXT
query      TEXT
backend    TEXT      -- duckduckgo/brave/serpapi
result_count INTEGER
created_at TIMESTAMP
```

**Interface:**
```python
def save_run(sentence, questions, model) -> int:         # returns run_id
def save_article(run_id, scraped_dict) -> int:           # returns article_id
def save_summary(article_id, question, summary_dict)
def save_query(run_id, question, query, backend, n)
def get_run_results(run_id) -> dict                      # full export
```

---

### 7. `models/output.py` — Output Schema (Pydantic)

```python
class CitedClaim(BaseModel):
    claim: str
    evidence: str

class ArticleSummary(BaseModel):
    url: str
    title: str
    domain: str
    source_type: str
    summary: str
    key_points: List[str]
    relevance_score: float
    cited_claims: List[CitedClaim]

class QuestionResult(BaseModel):
    question: str
    search_terms: List[str]
    articles: List[ArticleSummary]

class ResearchOutput(BaseModel):
    input_sentence: str
    run_id: int
    model_used: str
    questions: List[QuestionResult]
    total_sources: int
    run_seconds: float
    timestamp: str
```

---

## File Structure

```
researchtrawler/
├── researchtrawler.py         # CLI entry point
├── decomposer.py
├── searcher.py
├── scraper.py
├── summarizer.py
├── store.py
├── models/
│   ├── __init__.py
│   └── output.py
├── config.toml             # defaults (model, delays, db path, etc.)
├── requirements.txt
├── README.md
├── .env.example            # BRAVE_API_KEY, SERPAPI_KEY (optional)
├── tests/
│   ├── test_decomposer.py
│   ├── test_scraper.py
│   └── test_store.py
└── examples/
    └── sample_output.json  # show what a run looks like
```

---

## `requirements.txt`

```
# Core
ollama>=0.1.0
duckduckgo-search>=6.0.0
trafilatura>=1.9.0
newspaper3k>=0.2.8
dataset>=2.1.0
pydantic>=2.0.0
typer>=0.12.0
toml>=0.10.0
rich>=13.0.0          # pretty terminal output

# Optional
playwright>=1.40.0    # JS-heavy pages (install separately)
requests>=2.31.0
urllib3>=2.0.0
tiktoken>=0.5.0       # token counting
python-dotenv>=1.0.0  # .env support for API keys
```

---

## `config.toml`

```toml
[llm]
model = "mistral"
base_url = "http://localhost:11434"
temperature = 0.2
max_retries = 2

[pipeline]
n_questions = 4
n_search_terms = 2
n_results_per_query = 5
min_article_words = 100
max_article_words_for_llm = 3000

[scraper]
timeout_seconds = 10
request_delay_seconds = 1.5
respect_robots_txt = true
user_agent = "ResearchTrawler/0.1"

[storage]
db_path = "./research.db"
```

---

## Setup Instructions (for CLAUDE.md in repo)

```bash
# 1. Install Ollama
curl -fsSL https://ollama.com/install.sh | sh
ollama pull mistral

# 2. Clone and install
git clone https://github.com/yourname/researchtrawler
cd researchtrawler
pip install -r requirements.txt

# 3. (Optional) Brave Search API key
cp .env.example .env
# Add: BRAVE_API_KEY=your_key_here

# 4. Run
python researchtrawler.py "The geopolitical impact of rare earth mineral scarcity"
```

---

## Output Format

```json
{
  "input_sentence": "The geopolitical impact of rare earth mineral scarcity",
  "run_id": 1,
  "model_used": "mistral",
  "total_sources": 18,
  "run_seconds": 47.3,
  "timestamp": "2025-06-24T14:32:00Z",
  "questions": [
    {
      "question": "Which countries control the majority of rare earth mineral reserves?",
      "search_terms": ["rare earth mineral reserves by country 2024", "China rare earth dominance geopolitics"],
      "articles": [
        {
          "url": "https://example.com/rare-earths",
          "title": "China's Grip on Rare Earths",
          "domain": "reuters.com",
          "source_type": "news",
          "relevance_score": 0.91,
          "summary": "China controls approximately 60% of global rare earth production...",
          "key_points": [
            "China produces ~60% of global rare earths",
            "US has restarted Mountain Pass mine to reduce dependence",
            "Australia and Canada emerging as alternative suppliers"
          ],
          "cited_claims": [
            {
              "claim": "China dominates production",
              "evidence": "China produced 168,000 metric tons in 2023 per USGS data"
            }
          ]
        }
      ]
    }
  ]
}
```

---

## Development Phases

### Phase 1 — Core Pipeline (v0.1)
- [ ] `cli.py` with `typer`, basic arg parsing
- [ ] `decomposer.py` with Ollama + Mistral
- [ ] `searcher.py` with `duckduckgo-search`
- [ ] `scraper.py` with `trafilatura`
- [ ] `summarizer.py` with Ollama
- [ ] `store.py` with `dataset` + SQLite
- [ ] Basic `README.md` with install + usage

### Phase 2 — Robustness (v0.2)
- [ ] Brave Search API fallback
- [ ] `robots.txt` checking
- [ ] Retry logic and timeouts
- [ ] `rich` progress display
- [ ] Pydantic output validation
- [ ] Unit tests for all modules

### Phase 3 — Power Features (v0.3)
- [ ] `--use-browser` flag via Playwright for JS pages
- [ ] Reddit source support via `praw`
- [ ] arXiv source support via `arxiv` Python lib
- [ ] `researchtrawler query --run-id 5` to re-query stored runs
- [ ] Export to Markdown report
- [ ] `--watch` mode: re-run on topic every N hours

---

## Claude Code Prompts (Bootstrap Sequence)

Paste these into Claude Code in order to build the project:

**Prompt 1:**
> Create the project scaffolding for `researchtrawler` per the spec: directory structure, `requirements.txt`, `config.toml`, `.env.example`, and a `cli.py` entry point using `typer` that parses the input sentence and all flags listed in the spec. Do not implement pipeline logic yet — just wire up the CLI and print "Pipeline starting..." with the parsed args using `rich`.

**Prompt 2:**
> Implement `decomposer.py`. It should use the `ollama` Python library to call the local model. Stage A: sentence → JSON array of N research questions. Stage B: each question → JSON array of M search terms. Include retry logic for malformed JSON and strip markdown fences from LLM output before parsing. Use the prompt templates from the spec exactly.

**Prompt 3:**
> Implement `searcher.py` with `duckduckgo-search` as the primary backend. Include a 1.5-second delay between requests, `robots.txt` checking via `urllib.robotparser`, and the custom User-Agent from config. Return a list of dicts with `title`, `url`, `snippet` keys. Add a stub for a `BraveSearchBackend` class we'll fill in later.

**Prompt 4:**
> Implement `scraper.py` using `trafilatura` as primary and `newspaper3k` as fallback. Return the dict schema from the spec. Handle timeouts (10s), short articles (< 100 words → `fetch_ok=False`), and extract domain from URL. Add async support via `asyncio` + `aiohttp` so multiple URLs can be scraped concurrently with a semaphore of 5.

**Prompt 5:**
> Implement `summarizer.py`. It should take a scraped article dict and a research question string, truncate article text to 3000 words, fill the prompt template from the spec, call Ollama, and parse the structured JSON response into a Pydantic `ArticleSummary` model. Handle malformed JSON with one retry.

**Prompt 6:**
> Implement `store.py` using the `dataset` library. Create all four tables from the spec schema on first run if they don't exist. Implement `save_run`, `save_article`, `save_summary`, `save_query`, and `get_run_results` as specified. `get_run_results` should return a fully nested `ResearchOutput` Pydantic model.

**Prompt 7:**
> Wire everything together in `cli.py`. The pipeline should run stages in order: decompose → search → scrape (async) → summarize → store → output. Use `rich` Progress bars to show status. On completion, print the final `ResearchOutput` as pretty JSON to stdout (or write to `--output` path). Add a `--dry-run` flag that stops after decomposition and prints the questions + search terms only.

**Prompt 8:**
> Write unit tests in `tests/` for: (1) decomposer JSON parsing and fence-stripping, (2) scraper domain extraction and short-article handling, (3) store round-trip: save a run + article + summary, then retrieve it and verify field values. Mock the Ollama and network calls.

---

## Notes for Claude Code Sessions

- Always run `ollama serve` before starting a session
- The SQLite DB persists between runs — use `--db ./test.db` during development
- If Ollama is slow, switch to `phi3` model for faster iteration
- Test with short sentences first: `"coffee and productivity"` is a good smoke test
- The `--dry-run` flag is your best friend for testing decomposition without burning scrape budget

---

*Spec version: 1.0 | Target: Claude Code | Hardware: ASUS ROG Zephyrus G14 2024*
