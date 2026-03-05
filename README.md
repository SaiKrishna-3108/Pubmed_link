<<<<<<< HEAD
# Agentic AI Web Scraper

Multi-agent CLI pipeline for intelligent, self-correcting web scraping.
Orchestrated with **LangGraph** | Local LLM via **Ollama** | GPU-accelerated dedup.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt
playwright install chromium           # for dynamic pages

# 2. Pull your Ollama model (GPU is used automatically if available)
ollama pull llama3.1:8b

# 3. Scrape PROTAC linker papers from PubMed (2025+)
python agentic_scraper.py \
  --prompt "PROTAC papers 2025 linker names from PubMed" \
  --fields title,authors,linker_names,journal,doi,published_date \
  --output protac_linkers.csv \
  --format csv

# 4. General research example
python agentic_scraper.py \
  --prompt "best ergonomic keyboards 2024 reviews" \
  --fields product_name,price,rating,pros,cons,url \
  --output keyboards.json \
  --format json \
  --max-pages 20 \
  --depth 2
```

---

## CLI Arguments

| Argument               | Default        | Description                                  |
|------------------------|----------------|----------------------------------------------|
| `--prompt`             | *(required)*   | Natural language description of what to find |
| `--fields`             | *(required)*   | Comma-separated field names to extract        |
| `--output`             | `output.csv`   | Output file path                              |
| `--format`             | `csv`          | `csv` / `json` / `txt`                        |
| `--max-pages`          | `50`           | Maximum pages to scrape                       |
| `--max-links-per-page` | `10`           | Links discovered per page                     |
| `--depth`              | `1`            | Crawl depth (1 = no link following)           |
| `--model`              | `llama3.1:8b`  | Ollama model to use                           |
| `--dedup-threshold`    | `0.92`         | Semantic similarity cutoff for deduplication  |

---

## Agent Pipeline

```
User Prompt & Fields
       │
       ▼
 ┌─────────────┐
 │  Planner    │  Generates search queries + extraction prompt via Ollama
 └──────┬──────┘
        ▼
 ┌─────────────┐
 │   Search    │  DuckDuckGo + PubMed Entrez API → URLs
 └──────┬──────┘
        ▼
 ┌─────────────┐
 │   Scraper   │  requests (static) → Playwright (dynamic/bot-blocked)
 └──────┬──────┘        retries, depth crawling, link following
        ▼
 ┌─────────────┐
 │  Extractor  │  Ollama LLM parses page text → structured JSON per page
 └──────┬──────┘
        ▼
 ┌─────────────┐
 │  Validator  │  Scores: field coverage, hallucination check, key field presence
 └──────┬──────┘
        │
   score < 0.5?
   ┌────┴──────────────────────────┐
   ▼                               ▼
┌──────────────────┐         ┌──────────┐
│  Prompt Engineer │ ──────▶ │  Merger  │  normalize + semantic dedup (GPU)
│  (rewrites LLM   │         └────┬─────┘
│   prompt)        │              ▼
└──────────────────┘         ┌──────────┐
  (max 2 retries)            │  Output  │  CSV / JSON / TXT + terminal preview
                             └──────────┘
```

---

## Features Included

- **Multi-agent LangGraph orchestration** — planner, search, scraper, extractor, validator, prompt engineer, merger, output
- **DuckDuckGo search** (free, no API key)
- **PubMed Entrez API** fallback/supplement for biomedical papers
- **Static scraping** via `requests` with realistic browser headers
- **Dynamic scraping** via Playwright (Chromium) for JS-rendered or bot-protected pages
- **Bot detection handling** — auto-falls back to Playwright on 403/429 responses
- **Retry logic** — exponential backoff on request failures (up to 3 attempts)
- **Configurable depth** — follow links N levels deep with a per-page link cap
- **Ollama local LLM** — fully offline, runs on your laptop GPU
- **Automatic GPU detection** — `torch.cuda.is_available()` for embeddings
- **Semantic deduplication** — sentence-transformers (`all-MiniLM-L6-v2`) with cosine similarity on GPU
- **Normalization** — lowercase keys, strip whitespace, flatten lists to strings
- **Fallback exact dedup** if sentence-transformers unavailable
- **Prompt self-correction loop** — Validator scores output → Prompt Engineer rewrites if low quality → re-extract (max 2 retries)
- **Field coverage scoring** — checks % of required fields actually populated
- **Hallucination heuristic** — flags suspiciously long field values
- **Multi-format output** — CSV, JSON, plain TXT
- **Rich CLI** — progress bars, colorized agent headers, preview table
- **Configurable via CLI** — prompt, fields, format, depth, pages, model, threshold

---

## Features To Add (Roadmap)

- **Proxy rotation** — residential/datacenter proxy pool to avoid IP bans
- **CAPTCHA solving** — integrate 2captcha or anticaptcha for interactive challenges
- **Structured site maps** — use `sitemap.xml` for comprehensive crawling
- **Async scraping** — `aiohttp` + `asyncio` for 5–10× speed improvement
- **Incremental / resumable runs** — checkpoint state to disk; resume after interruption
- **LLM caching** — cache extraction results per URL hash to avoid re-processing
- **Vector store memory** — store extracted records in a local ChromaDB/FAISS for cross-run dedup
- **Interactive feedback** — pause after validation and ask user "looks good?" before continuing
- **Multiple output sinks** — write to SQLite, PostgreSQL, or Google Sheets in addition to files
- **Rate-limit awareness** — parse `Retry-After` headers and `robots.txt` rules
- **JavaScript click/scroll simulation** — Playwright interactions for infinite-scroll pages
- **Scheduled runs** — cron-style scheduling for periodic re-scraping
- **Diff mode** — compare new run against previous output, report only changes
- **Custom site adapters** — pluggable extractors for well-known sites (PubMed, arXiv, etc.)

---

## Notes

- Ollama must be running locally: `ollama serve`
- For GPU embeddings install PyTorch matching your CUDA version:
  `pip install torch --index-url https://download.pytorch.org/whl/cu121`
- PubMed scraping works best with `--max-pages 50-200`; the Entrez API is automatically triggered when the planner detects biomedical intent
=======
# Pubmed_link
This repository is about extracting the links of specific topic from specific sites like arxiv and pubmed
>>>>>>> 91801892f57b3a5a453f9f29d1fa832ad26f7906
