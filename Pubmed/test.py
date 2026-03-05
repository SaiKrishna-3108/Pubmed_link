#!/usr/bin/env python3
"""
agentic_scraper.py — Agentic AI Web Scraper (CLI)
==================================================
Multi-agent pipeline orchestrated with LangGraph.

Fixes in this version:
  - GPU auto-detection + forced CUDA for Ollama and sentence-transformers
  - Linker extraction: broad chemistry-aware prompt, never copies from user query
  - Bot-blocking: skip known paywalled domains, rotate user agents, smart delays
  - PubMed batching: smaller batches + retry + exponential backoff on connection errors

Usage:
  python agentic_scraper.py \
    --prompt "PROTAC papers 2025 linker names from PubMed" \
    --fields title,authors,linker_names,journal,doi,published_date \
    --output protac_linkers.csv --format csv
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, TypedDict

import requests
from bs4 import BeautifulSoup
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langgraph.graph import StateGraph, END
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn, track

console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# GPU — manual force function (call this if auto-detect misses your GPU)
# ─────────────────────────────────────────────────────────────────────────────

def force_gpu(device_id: int = 0) -> str:
    """
    Manually force CUDA GPU usage.
    Tries several approaches in order:
      1. Set CUDA_VISIBLE_DEVICES env var
      2. torch.cuda — warm up with a small tensor to verify the GPU is real
      3. Set Ollama env vars (OLLAMA_NUM_GPU / CUDA_VISIBLE_DEVICES)
    Returns the device string: 'cuda:N' or 'cpu' if GPU truly unavailable.
    """
    # Step 1 — tell all libraries which GPU to use
    os.environ["CUDA_VISIBLE_DEVICES"]  = str(device_id)
    os.environ["CUDA_DEVICE_ORDER"]     = "PCI_BUS_ID"
    os.environ["OLLAMA_NUM_GPU"]        = "99"   # Ollama: offload all layers
    os.environ["OLLAMA_GPU_LAYERS"]     = "99"

    try:
        import torch

        if not torch.cuda.is_available():
            console.print(
                "[red bold]CUDA not available to torch.\n"
                "[yellow]Check: nvidia-smi  |  nvcc --version  |  "
                "pip install torch --index-url https://download.pytorch.org/whl/cu121"
            )
            return "cpu"

        # Step 2 — warm-up tensor to confirm the device is live
        device = f"cuda:{device_id}"
        try:
            _ = torch.zeros(1, device=device)
        except RuntimeError as e:
            console.print(f"[red]GPU warm-up failed on {device}: {e}")
            return "cpu"

        name  = torch.cuda.get_device_name(device_id)
        mem   = torch.cuda.get_device_properties(device_id).total_memory // (1024 ** 2)
        compute = torch.cuda.get_device_capability(device_id)
        console.print(
            f"  [green bold]GPU FORCED: {name}  |  {mem} MB VRAM  |  "
            f"Compute {compute[0]}.{compute[1]}  |  device={device} ✓"
        )
        # Also tell sentence-transformers / HuggingFace
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        return device

    except ImportError:
        console.print(
            "[red]torch not installed.\n"
            "[yellow]Run: pip install torch --index-url https://download.pytorch.org/whl/cu121"
        )
        return "cpu"


# DEVICE is set in main() after parsing --device arg; default here is auto
DEVICE: str = "cpu"


def get_llm(model: str) -> OllamaLLM:
    """Return an Ollama LLM. num_gpu=-1 tells Ollama to offload everything to GPU."""
    on_gpu = DEVICE.startswith("cuda") or DEVICE == "mps"
    return OllamaLLM(model=model, temperature=0, num_gpu=-1 if on_gpu else 0)


# ─────────────────────────────────────────────────────────────────────────────
# Domain blocklist  (known paywalled / always-403 academic publishers)
# ─────────────────────────────────────────────────────────────────────────────

BLOCKED_DOMAINS = {
    "sciencedirect.com", "elsevier.com", "cell.com",
    "acs.org", "pubs.acs.org",
    "wiley.com", "onlinelibrary.wiley.com",
    "springer.com", "link.springer.com",
    "nature.com", "rsc.org", "pubs.rsc.org",
    "tandfonline.com", "taylorandfrancis.com",
    "karger.com", "thieme.de", "degruyter.com",
    "jamanetwork.com", "nejm.org", "thelancet.com",
    "bmj.com", "mdpi.com",          # mdpi usually OK but slow
}

# Domains that Playwright can actually unlock (login-wall-free)
PLAYWRIGHT_FRIENDLY = {
    "pubmed.ncbi.nlm.nih.gov",
    "ncbi.nlm.nih.gov",
    "europepmc.org",
    "biorxiv.org",
    "arxiv.org",
    "chemrxiv.org",
    "researchgate.net",
}


def is_blocked_domain(url: str) -> bool:
    from urllib.parse import urlparse
    host = urlparse(url).netloc.lower().lstrip("www.")
    return any(host == d or host.endswith("." + d) for d in BLOCKED_DOMAINS)


def is_playwright_friendly(url: str) -> bool:
    from urllib.parse import urlparse
    host = urlparse(url).netloc.lower().lstrip("www.")
    return any(host == d or host.endswith("." + d) for d in PLAYWRIGHT_FRIENDLY)


# ─────────────────────────────────────────────────────────────────────────────
# Rotating user-agents
# ─────────────────────────────────────────────────────────────────────────────

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:125.0) Gecko/20100101 Firefox/125.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_4) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36 Edg/122.0.0.0",
]


def random_headers() -> Dict[str, str]:
    return {
        "User-Agent":      random.choice(USER_AGENTS),
        "Accept":          "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection":      "keep-alive",
        "DNT":             "1",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest":  "document",
        "Sec-Fetch-Mode":  "navigate",
        "Sec-Fetch-Site":  "none",
        "Sec-Fetch-User":  "?1",
        "Cache-Control":   "max-age=0",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Biomedical keyword detection
# ─────────────────────────────────────────────────────────────────────────────

PUBMED_KEYWORDS = {
    "pubmed", "protac", "proteolysis", "linker", "drug", "clinical",
    "cancer", "molecule", "biochem", "biomedical", "pharmacol", "ligase",
    "e3 ligase", "ubiquitin", "degrader", "bifunctional", "warhead",
    "crbn", "vhl", "mdm2", "brd4", "kinase", "inhibitor", "receptor",
}


def _is_biomedical(text: str) -> bool:
    lower = text.lower()
    return any(kw in lower for kw in PUBMED_KEYWORDS)


# ─────────────────────────────────────────────────────────────────────────────
# Chemistry-aware linker extraction prompt (never copies from user query)
# ─────────────────────────────────────────────────────────────────────────────

LINKER_EXTRACTION_PROMPT = """You are an expert medicinal chemist specializing in PROTAC molecules.

Your task: read the abstract/text below and extract EVERY chemical linker name or linker type mentioned.

DEFINITION — A PROTAC linker is the chemical tether connecting the target-protein binder to the E3-ligase recruiter.

LINKER CATEGORIES to look for (not exhaustive — find ALL that appear):
  PEG-based     : PEG1, PEG2, PEG3, PEG4, PEG5, PEG6, PEG linker, polyethylene glycol
  Alkyl chains  : C2, C3, C4, C5, C6, C8, C12 alkyl, methylene, ethylene, propylene, butylene linker
  Amide/ester   : amide linker, ester linker, carbamate, urea linker
  Heterocycles  : piperazine, piperidine, morpholine, triazole, oxazole, pyrazole linker
  Click chemistry: click linker, CuAAC, DBCO-azide, triazole click
  Rigid linkers : biphenyl, stilbene, alkyne linker, aryl linker
  Thio-based    : thioether, disulfide, maleimide linker
  Mixed/named   : ACBI1 linker, SJF-0628 linker, photoswitchable linker, azo linker, cleavable linker
  ANY other specific chemical linker name mentioned in the text

IMPORTANT RULES:
  - Extract ONLY linker names/types ACTUALLY WRITTEN in the text below.
  - Do NOT use words from the user's search query or prompt.
  - Do NOT hallucinate or invent linkers not present.
  - If the text says "flexible linker", "rigid linker", "long PEG chain" — include those too.
  - Return [] if no linker is mentioned at all.

Return a JSON array, each element has these fields:
  title, authors, linker_names, journal, doi, published_date

linker_names should be a comma-separated string of ALL linkers found, e.g. "PEG3, alkyl C4, piperazine"
Use null for any field not present in the text.
Return [] if nothing relevant is found.

No markdown fences. No explanation. Only valid JSON."""


# ─────────────────────────────────────────────────────────────────────────────
# Shared State
# ─────────────────────────────────────────────────────────────────────────────

class ScraperState(TypedDict):
    user_prompt:        str
    fields:             List[str]
    output_format:      str
    output_file:        str
    model:              str
    config:             Dict[str, Any]
    search_queries:     List[str]
    urls:               List[str]
    visited_urls:       List[str]
    raw_pages:          List[Dict]
    extracted_data:     List[Dict]
    merged_data:        List[Dict]
    extraction_prompt:  str
    validation_score:   float
    validation_issues:  List[str]
    retry_count:        int
    errors:             List[str]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def clean_text(html: str, max_chars: int = 5000) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    return " ".join(soup.get_text(separator=" ").split())[:max_chars]


def safe_json_array(text: str) -> List[Dict]:
    # Strip markdown fences if present
    text = re.sub(r'```(?:json)?', '', text).strip()
    match = re.search(r'\[.*\]', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return []


def safe_json_obj(text: str) -> Dict:
    text = re.sub(r'```(?:json)?', '', text).strip()
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# PubMed Entrez helpers
# ─────────────────────────────────────────────────────────────────────────────

PUBMED_SEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_FETCH  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def pubmed_search_ids(term: str, max_results: int = 100) -> List[str]:
    params = {
        "db": "pubmed", "term": term,
        "retmax": max_results, "retmode": "json", "sort": "date",
    }
    for attempt in range(4):
        try:
            resp = requests.get(PUBMED_SEARCH, params=params, timeout=25)
            resp.raise_for_status()
            ids = resp.json()["esearchresult"]["idlist"]
            console.print(f"  PubMed Entrez -> {len(ids)} IDs")
            return ids
        except Exception as e:
            wait = 3 * (2 ** attempt)
            console.print(f"  [yellow]PubMed search attempt {attempt+1} failed: {e} — retrying in {wait}s")
            time.sleep(wait)
    return []


def pubmed_fetch_abstracts(pmids: List[str], batch_size: int = 10) -> List[Dict]:
    """
    Fetch PubMed abstracts in small batches with retries and backoff.
    Batch size reduced to 10 to avoid connection resets.
    """
    papers = []
    total_batches = (len(pmids) + batch_size - 1) // batch_size

    for i in range(0, len(pmids), batch_size):
        chunk      = pmids[i:i+batch_size]
        batch_num  = i // batch_size + 1
        params     = {
            "db": "pubmed", "id": ",".join(chunk),
            "retmode": "xml", "rettype": "abstract",
        }
        success = False
        for attempt in range(4):
            try:
                resp = requests.get(PUBMED_FETCH, params=params, timeout=30)
                resp.raise_for_status()
                batch = _parse_pubmed_xml(resp.text)
                papers.extend(batch)
                console.print(f"  [green]Batch {batch_num}/{total_batches}: {len(batch)} papers")
                success = True
                break
            except Exception as e:
                wait = 5 * (2 ** attempt)
                console.print(f"  [yellow]Batch {batch_num} attempt {attempt+1} failed: {str(e)[:60]} — wait {wait}s")
                time.sleep(wait)

        if not success:
            console.print(f"  [red]Batch {batch_num} permanently failed — skipping")

        # Polite delay between batches to avoid NCBI rate limiting
        time.sleep(1.0 + random.uniform(0.2, 0.8))

    return papers


def _parse_pubmed_xml(xml_data: str) -> List[Dict]:
    papers = []
    try:
        root = ET.fromstring(xml_data)
    except ET.ParseError:
        return papers

    for article in root.findall(".//PubmedArticle"):
        try:
            pmid     = article.findtext(".//PMID", "")
            title    = article.findtext(".//ArticleTitle", "").strip()
            abstract = " ".join(
                (p.text or "") for p in article.findall(".//AbstractText") if p.text
            ).strip()
            if not abstract:
                continue

            authors = []
            for author in article.findall(".//Author")[:6]:
                last  = author.findtext("LastName", "")
                first = author.findtext("ForeName", "")
                if last:
                    authors.append(f"{last} {first}".strip())

            pub_date = article.find(".//PubDate")
            year     = pub_date.findtext("Year",  "") if pub_date is not None else ""
            month    = pub_date.findtext("Month", "") if pub_date is not None else ""
            date_str = f"{year}-{month}" if month else year

            doi = ""
            for id_elem in article.findall(".//ArticleId"):
                if id_elem.get("IdType") == "doi":
                    doi = id_elem.text or ""

            journal = article.findtext(".//Journal/Title", "")

            papers.append({
                "url":  f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                "text": (
                    f"TITLE: {title}\n"
                    f"AUTHORS: {', '.join(authors)}\n"
                    f"JOURNAL: {journal}\n"
                    f"DATE: {date_str}\n"
                    f"DOI: {doi}\n"
                    f"PMID: {pmid}\n"
                    f"ABSTRACT: {abstract}"
                ),
                "_meta": {
                    "title":          title,
                    "authors":        ", ".join(authors),
                    "journal":        journal,
                    "published_date": date_str,
                    "doi":            doi,
                    "pmid":           pmid,
                    "pubmed_url":     f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                },
            })
        except Exception:
            continue
    return papers


# ─────────────────────────────────────────────────────────────────────────────
# Agent 1 — Planner
# ─────────────────────────────────────────────────────────────────────────────

def planner_agent(state: ScraperState) -> ScraperState:
    console.rule("[bold blue]Planner Agent")

    force_pubmed = _is_biomedical(state["user_prompt"])
    if force_pubmed:
        console.print("  [cyan]Biomedical keywords -> PubMed mode ON")

    llm    = get_llm(state["model"])
    prompt = PromptTemplate.from_template(
        """You are a web research expert.

User goal: {user_prompt}
Fields to extract: {fields}

Generate 3 short (3-6 word) search queries.
Respond ONLY in this exact JSON (no markdown):
{{
  "queries": ["query1", "query2", "query3"]
}}"""
    )
    chain = prompt | llm

    try:
        resp    = chain.invoke({"user_prompt": state["user_prompt"], "fields": ", ".join(state["fields"])})
        data    = safe_json_obj(resp)
        queries = data.get("queries") or []
    except Exception as e:
        console.print(f"  [yellow]Planner LLM error: {e}")
        queries = []

    if not queries:
        words   = [w for w in state["user_prompt"].split() if len(w) > 3][:6]
        queries = [" ".join(words[:4]), " ".join(words[:3]) + " 2025", " ".join(words[1:5])]

    # Use the chemistry-aware extraction prompt if linker_names is a field
    if "linker_names" in state["fields"] or "linker" in state["user_prompt"].lower():
        ep = LINKER_EXTRACTION_PROMPT
        console.print("  [cyan]Using chemistry-aware linker extraction prompt")
    else:
        ep = (
            f"Extract ALL of the following fields from the text: {', '.join(state['fields'])}. "
            "Return a JSON array where each element is a JSON object with exactly those field names. "
            "Use null for missing fields. Return [] if nothing relevant is found. "
            "No markdown fences. No explanation."
        )

    console.print(f"  Queries    : {queries}")
    console.print(f"  PubMed mode: {force_pubmed}")

    state["search_queries"]           = queries
    state["extraction_prompt"]        = ep
    state["config"]["use_pubmed_api"] = force_pubmed
    return state


# ─────────────────────────────────────────────────────────────────────────────
# Agent 2 — Search
# ─────────────────────────────────────────────────────────────────────────────

def search_agent(state: ScraperState) -> ScraperState:
    console.rule("[bold blue]Search Agent")
    cfg       = state["config"]
    max_pages = cfg.get("max_pages", 100)
    max_per_q = min(cfg.get("max_links_per_page", 10), 10)
    visited   = set(state.get("visited_urls", []))
    urls: List[str] = []

    # DuckDuckGo — filter blocked domains immediately
    ddg_urls = _ddg_search(state["search_queries"], max_per_q, state)
    for url in ddg_urls:
        if url not in visited and not is_blocked_domain(url):
            urls.append(url)
            visited.add(url)
        elif is_blocked_domain(url):
            console.print(f"  [dim]Skipped blocked domain: {url[:55]}")

    # PubMed pipeline (always on for biomedical)
    if cfg.get("use_pubmed_api", False) or len(urls) < 3:
        pubmed_pages = _pubmed_pipeline(state)
        existing     = list(state.get("raw_pages", []))
        state["raw_pages"] = existing + pubmed_pages
        console.print(f"  PubMed pages ready: [bold]{len(pubmed_pages)}")

    urls = urls[:max_pages]
    console.print(f"  DDG URLs (non-blocked): {len(urls)}")

    state["urls"]         = urls
    state["visited_urls"] = list(visited)
    return state


def _ddg_search(queries: List[str], max_per_q: int, state: ScraperState) -> List[str]:
    urls: List[str] = []
    for query in queries:
        for attempt in range(3):
            try:
                try:
                    from ddgs import DDGS
                except ImportError:
                    try:
                        from duckduckgo_search import DDGS
                    except ImportError:
                        console.print("  [red]Install ddgs: pip install ddgs")
                        return urls

                with DDGS() as d:
                    results = list(d.text(query, max_results=max_per_q))
                for r in results:
                    href = r.get("href") or r.get("url", "")
                    if href:
                        urls.append(href)
                console.print(f"  DDG '{query[:50]}' -> {len(results)} results")
                time.sleep(random.uniform(1.5, 2.5))   # randomized delay
                break
            except Exception as e:
                if attempt == 2:
                    state["errors"].append(f"DDG '{query[:30]}': {e}")
                    console.print(f"  [yellow]DDG failed: {e}")
                time.sleep(3 * (attempt + 1))
    return urls


def _pubmed_pipeline(state: ScraperState) -> List[Dict]:
    prompt_lower = state["user_prompt"].lower()

    year_match = re.search(r'\b(20\d\d)\b', state["user_prompt"])
    year       = year_match.group(1) if year_match else "2025"

    topic_parts = []
    if "protac" in prompt_lower:
        topic_parts.append(
            '(PROTAC[Title/Abstract] OR "proteolysis targeting chimera"[Title/Abstract])'
        )
    if "linker" in prompt_lower:
        topic_parts.append(
            '(linker[Title/Abstract] OR "PEG linker"[Title/Abstract] OR '
            '"alkyl linker"[Title/Abstract] OR "chemical linker"[Title/Abstract])'
        )
    if not topic_parts:
        words       = [w for w in state["user_prompt"].split() if len(w) > 4][:3]
        topic_parts = [f'{w}[Title/Abstract]' for w in words]

    date_filter = f'("{year}/01/01"[Date - Publication] : "3000"[Date - Publication])'
    term        = " AND ".join(topic_parts + [date_filter])

    max_results = state["config"].get("max_pages", 100)
    pmids       = pubmed_search_ids(term, max_results)

    if not pmids:
        simple = 'PROTAC[Title/Abstract] AND linker[Title/Abstract]'
        console.print(f"  [yellow]Retrying with simpler query: {simple}")
        pmids = pubmed_search_ids(simple, max_results)

    if not pmids:
        state["errors"].append("PubMed returned 0 results")
        return []

    return pubmed_fetch_abstracts(pmids, batch_size=10)


# ─────────────────────────────────────────────────────────────────────────────
# Agent 3 — Scraper
# ─────────────────────────────────────────────────────────────────────────────

def scraper_agent(state: ScraperState) -> ScraperState:
    console.rule("[bold blue]Scraper Agent")
    cfg       = state["config"]
    depth     = cfg.get("depth", 1)
    max_links = cfg.get("max_links_per_page", 5)
    pages     = list(state.get("raw_pages", []))
    visited   = set(state["visited_urls"])

    if not state["urls"]:
        console.print(f"  No DDG URLs — PubMed pages ready: {len(pages)}")
        state["raw_pages"] = pages
        return state

    for url in track(state["urls"], description="Scraping..."):
        # Playwright-friendly domains go straight to Playwright (skip 403 dance)
        if is_playwright_friendly(url):
            page = _fetch_dynamic(url, state)
        else:
            page = _fetch_static(url, state)

        if page:
            pages.append(page)

        if depth > 1 and page:
            for cu in _extract_links(page.get("html", ""), url)[:max_links]:
                if cu not in visited and not is_blocked_domain(cu):
                    visited.add(cu)
                    cp = _fetch_static(cu, state)
                    if cp:
                        pages.append(cp)

        time.sleep(random.uniform(0.5, 1.2))

    console.print(f"  Total pages: [bold]{len(pages)}")
    state["raw_pages"]    = pages
    state["visited_urls"] = list(visited)
    return state


def _fetch_static(url: str, state: ScraperState, retries: int = 3) -> Optional[Dict]:
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=random_headers(), timeout=15)
            if resp.status_code == 200:
                html = resp.text
                text = clean_text(html)
                if len(text) > 100:
                    return {"url": url, "html": html, "text": text}
            elif resp.status_code in (403, 429, 503):
                # Try Playwright once on bot-block
                return _fetch_dynamic(url, state)
            elif resp.status_code == 404:
                return None
        except requests.RequestException as e:
            if attempt == retries - 1:
                state["errors"].append(f"Fetch {url[:40]}: {e}")
        time.sleep(2 ** attempt + random.uniform(0, 1))
    return None


def _fetch_dynamic(url: str, state: ScraperState) -> Optional[Dict]:
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    "--no-sandbox",
                    "--disable-blink-features=AutomationControlled",
                    "--disable-dev-shm-usage",
                ],
            )
            ctx = browser.new_context(
                user_agent=random.choice(USER_AGENTS),
                locale="en-US",
                timezone_id="America/New_York",
                viewport={"width": 1280, "height": 800},
                java_script_enabled=True,
                extra_http_headers={
                    "Accept-Language": "en-US,en;q=0.9",
                    "Accept-Encoding": "gzip, deflate, br",
                },
            )
            # Remove webdriver fingerprint
            ctx.add_init_script(
                "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
            )
            page = ctx.new_page()
            page.goto(url, timeout=28000, wait_until="domcontentloaded")
            page.wait_for_timeout(random.randint(1800, 3000))
            html = page.content()
            browser.close()
        text = clean_text(html)
        return {"url": url, "html": html, "text": text} if len(text) > 100 else None
    except Exception as e:
        state["errors"].append(f"Playwright {url[:40]}: {e}")
        return None


def _extract_links(html: str, base_url: str) -> List[str]:
    from urllib.parse import urljoin, urlparse
    soup   = BeautifulSoup(html, "html.parser")
    domain = urlparse(base_url).netloc
    links  = set()
    for a in soup.find_all("a", href=True):
        full = urljoin(base_url, a["href"])
        p    = urlparse(full)
        if p.netloc == domain and p.scheme in ("http", "https"):
            links.add(full)
    return list(links)


# ─────────────────────────────────────────────────────────────────────────────
# Agent 4 — Extractor
# ─────────────────────────────────────────────────────────────────────────────

def extractor_agent(state: ScraperState) -> ScraperState:
    console.rule("[bold blue]Extractor Agent")

    if not state["raw_pages"]:
        console.print("  [red]No pages to extract from!")
        state["extracted_data"] = []
        return state

    fields_str = ", ".join(state["fields"])
    ep         = state["extraction_prompt"]
    model_name = state["model"]

    # ── How many workers? ────────────────────────────────────────────────────
    # Ollama processes one token stream at a time on GPU, but we can pipeline
    # multiple requests. 4 workers gives ~3-4x speedup with minimal queue wait.
    num_workers = state["config"].get("extract_workers", 4)
    console.print(f"  Parallel workers: [cyan]{num_workers}  "
                  f"| Pages to process: [cyan]{len(state['raw_pages'])}")

    prompt_template = PromptTemplate.from_template(
        """{extraction_prompt}

Required output fields: {fields}

--- TEXT START ---
{text}
--- TEXT END ---"""
    )

    def _extract_one(page: Dict) -> List[Dict]:
        """Run extraction for a single page. Called from thread pool."""
        meta   = page.get("_meta", {})
        # Each thread gets its own LLM instance (thread-safe)
        llm    = get_llm(model_name)
        chain  = prompt_template | llm
        out: List[Dict] = []
        try:
            response = chain.invoke({
                "extraction_prompt": ep,
                "fields":            fields_str,
                "text":              page["text"][:4000],
            })
            items = safe_json_array(response)

            if items:
                for item in items:
                    if isinstance(item, dict):
                        for k, v in meta.items():
                            nk = k.lower().replace(" ", "_")
                            if not item.get(nk) and not item.get(k):
                                item[nk] = v
                        item["_source_url"] = page["url"]
                        out.append(item)
            if not out and meta:
                record = {k.lower().replace(" ", "_"): v for k, v in meta.items()}
                record["_source_url"] = page["url"]
                out.append(record)

        except Exception as e:
            state["errors"].append(f"Extract {page['url'][:40]}: {e}")
            if meta:
                record = {k.lower().replace(" ", "_"): v for k, v in meta.items()}
                record["_source_url"] = page["url"]
                out.append(record)
        return out

    # ── Parallel execution with live progress bar ────────────────────────────
    results: List[Dict] = []
    pages = state["raw_pages"]

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Extracting...", total=len(pages))

        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = {pool.submit(_extract_one, p): p for p in pages}
            for future in as_completed(futures):
                try:
                    results.extend(future.result())
                except Exception as e:
                    state["errors"].append(f"Thread error: {e}")
                progress.advance(task)

    console.print(f"  Records extracted: [bold]{len(results)}")
    state["extracted_data"] = results
    return state


# ─────────────────────────────────────────────────────────────────────────────
# Agent 5 — Validator
# ─────────────────────────────────────────────────────────────────────────────

def validator_agent(state: ScraperState) -> ScraperState:
    console.rule("[bold blue]Validator Agent")
    data   = state["extracted_data"]
    issues: List[str] = []
    score  = 1.0

    if not data:
        state["validation_score"]  = 0.0
        state["validation_issues"] = ["No records extracted"]
        console.print("  [red]Score: 0.0 — no data")
        return state

    norm_fields  = [f.lower().replace(" ", "_") for f in state["fields"]]
    total_cells  = len(data) * len(norm_fields)
    filled_cells = sum(
        1 for item in data for f in norm_fields
        if item.get(f) and str(item[f]).strip() not in ("", "null", "None", "none")
    )
    coverage = filled_cells / total_cells if total_cells else 0.0

    # "linker_names" being empty is expected (not all abstracts mention linkers)
    # — don't penalise heavily for it
    linker_field   = "linker_names"
    non_linker_f   = [f for f in norm_fields if f != linker_field]
    if non_linker_f:
        nl_total  = len(data) * len(non_linker_f)
        nl_filled = sum(1 for item in data for f in non_linker_f
                        if item.get(f) and str(item[f]).strip() not in ("","null","None","none"))
        nl_cov = nl_filled / nl_total if nl_total else 0.0
        if nl_cov < 0.3:
            issues.append(f"Core field coverage low ({nl_cov:.0%})")
            score *= 0.5

    key_field = norm_fields[0]
    key_hits  = sum(1 for item in data if item.get(key_field))
    if len(data) > 0 and key_hits / len(data) < 0.4:
        issues.append(f"Primary field '{key_field}' sparse ({key_hits}/{len(data)})")
        score *= 0.7

    console.print(
        f"  Records: {len(data)} | Coverage: {coverage:.0%} | "
        f"Score: {score:.2f} | Issues: {issues or ['none']}"
    )
    state["validation_score"]  = score
    state["validation_issues"] = issues
    return state


# ─────────────────────────────────────────────────────────────────────────────
# Agent 6 — Prompt Engineer
# ─────────────────────────────────────────────────────────────────────────────

def prompt_engineer_agent(state: ScraperState) -> ScraperState:
    console.rule("[bold blue]Prompt Engineer Agent")
    llm = get_llm(state["model"])

    example = {f: f"<{f}_value>" for f in state["fields"]}
    prompt  = PromptTemplate.from_template(
        """You are a prompt engineering expert for structured data extraction.

Validation issues:
{issues}

Current (weak) prompt:
{current_prompt}

Required fields: {fields}
Target JSON format: {example}

Rewrite the extraction prompt to be more explicit and fix each issue.
Crucially: do NOT include example values from the user query — only extract what is in the text.
Return ONLY the improved prompt text."""
    )
    chain = prompt | llm
    try:
        improved = chain.invoke({
            "issues":         "; ".join(state["validation_issues"]) or "low quality",
            "current_prompt": state["extraction_prompt"],
            "fields":         ", ".join(state["fields"]),
            "example":        json.dumps([example]),
        }).strip()
        if improved and len(improved) > 40:
            state["extraction_prompt"] = improved
            console.print(f"  Prompt updated ({len(improved)} chars)")
    except Exception as e:
        console.print(f"  [red]Prompt engineer error: {e}")

    state["retry_count"] = state.get("retry_count", 0) + 1
    return state


# ─────────────────────────────────────────────────────────────────────────────
# Agent 7 — Merger (normalize + semantic dedup on GPU)
# ─────────────────────────────────────────────────────────────────────────────

def merger_agent(state: ScraperState) -> ScraperState:
    console.rule("[bold blue]Merger Agent")
    data = state["extracted_data"]

    if not data:
        state["merged_data"] = []
        return state

    normalized: List[Dict] = []
    for item in data:
        clean: Dict = {}
        for k, v in item.items():
            key = k.strip().lower().replace(" ", "_").replace("-", "_")
            if isinstance(v, list):
                val = ", ".join(str(x) for x in v)
            elif v is None:
                val = ""
            else:
                val = str(v).strip()
            clean[key] = val
        normalized.append(clean)

    threshold = state["config"].get("dedup_threshold", 0.92)
    merged    = _semantic_dedup(normalized, state["fields"], threshold)

    console.print(f"  {len(data)} raw -> {len(merged)} after dedup")
    state["merged_data"] = merged
    return state


def _semantic_dedup(data: List[Dict], fields: List[str], threshold: float = 0.92) -> List[Dict]:
    if len(data) <= 1:
        return data
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity

        console.print(f"  Semantic dedup on: [cyan]{DEVICE.upper()}")
        model = SentenceTransformer("all-MiniLM-L6-v2", device=DEVICE)
        norm_f       = [f.lower().replace(" ", "_") for f in fields[:3]]
        fingerprints = [
            " ".join(str(item.get(f, "")) for f in norm_f) or str(item)
            for item in data
        ]
        embeddings = model.encode(
            fingerprints, batch_size=128 if DEVICE != "cpu" else 32,
            show_progress_bar=False, convert_to_numpy=True,
        )
        sims = cosine_similarity(embeddings)

        keep = [True] * len(data)
        for i in range(len(data)):
            if not keep[i]:
                continue
            for j in range(i + 1, len(data)):
                if keep[j] and sims[i][j] > threshold:
                    keep[j] = False

        result = [item for item, k in zip(data, keep) if k]
        return result

    except Exception as e:
        console.print(f"  [yellow]Semantic dedup unavailable ({e}) — exact dedup")
        norm_f = [f.lower().replace(" ", "_") for f in fields[:3]]
        seen: set   = set()
        result: List[Dict] = []
        for item in data:
            key = tuple(item.get(f, "") for f in norm_f)
            if key not in seen:
                seen.add(key)
                result.append(item)
        return result


# ─────────────────────────────────────────────────────────────────────────────
# Agent 8 — Output
# ─────────────────────────────────────────────────────────────────────────────

def output_agent(state: ScraperState) -> ScraperState:
    console.rule("[bold blue]Output Agent")
    data = state["merged_data"]
    fmt  = state["output_format"].lower()
    path = state["output_file"]

    if not data:
        console.print("  [red]No data to write.")
        return state

    all_keys = [
        k for k in list({k for item in data for k in item.keys()})
        if not k.startswith("_")
    ]

    if fmt == "csv":
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(data)

    elif fmt == "json":
        clean = [{k: v for k, v in item.items() if not k.startswith("_")} for item in data]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(clean, f, indent=2, ensure_ascii=False)

    elif fmt in ("txt", "text"):
        with open(path, "w", encoding="utf-8") as f:
            for i, item in enumerate(data, 1):
                f.write(f"{'─'*60}\nRecord {i}\n{'─'*60}\n")
                for k, v in item.items():
                    if not k.startswith("_"):
                        f.write(f"  {k:<26}: {v}\n")
                f.write("\n")
    else:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    console.print(f"  [green bold]Saved {len(data)} records -> {path}")

    # Terminal preview
    norm_fields = [
        f.lower().replace(" ", "_") for f in state["fields"]
        if f.lower().replace(" ", "_") in all_keys
    ][:4]
    if norm_fields:
        table = Table(title=f"Preview — {min(10, len(data))} of {len(data)}", show_lines=True)
        for f in norm_fields:
            table.add_column(f, max_width=36, overflow="fold")
        for row in data[:10]:
            table.add_row(*[str(row.get(f, ""))[:34] for f in norm_fields])
        console.print(table)

    return state


# ─────────────────────────────────────────────────────────────────────────────
# Router
# ─────────────────────────────────────────────────────────────────────────────

def route_after_validation(state: ScraperState) -> str:
    if state["validation_score"] < 0.5 and state.get("retry_count", 0) < 2:
        console.print(f"  [yellow]Score {state['validation_score']:.2f} < 0.5 -> rewriting prompt")
        return "prompt_engineer"
    return "merger"


# ─────────────────────────────────────────────────────────────────────────────
# Build LangGraph
# ─────────────────────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(ScraperState)
    g.add_node("planner",         planner_agent)
    g.add_node("search",          search_agent)
    g.add_node("scraper",         scraper_agent)
    g.add_node("extractor",       extractor_agent)
    g.add_node("validator",       validator_agent)
    g.add_node("prompt_engineer", prompt_engineer_agent)
    g.add_node("merger",          merger_agent)
    g.add_node("output",          output_agent)

    g.set_entry_point("planner")
    g.add_edge("planner",         "search")
    g.add_edge("search",          "scraper")
    g.add_edge("scraper",         "extractor")
    g.add_edge("extractor",       "validator")
    g.add_conditional_edges(
        "validator", route_after_validation,
        {"prompt_engineer": "prompt_engineer", "merger": "merger"}
    )
    g.add_edge("prompt_engineer", "extractor")
    g.add_edge("merger",          "output")
    g.add_edge("output",          END)
    return g.compile()


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="agentic_scraper",
        description="Agentic AI Web Scraper — multi-agent LangGraph pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
GPU usage:
  --device cuda        auto-detect GPU 0
  --device cuda:1      use second GPU
  --device cpu         force CPU

Examples:
  python agentic_scraper.py \\
      --prompt "PROTAC papers 2025 linker names from PubMed" \\
      --fields title,authors,linker_names,journal,doi,published_date \\
      --output protac_linkers.csv --format csv --device cuda --workers 6
        """
    )
    p.add_argument("--prompt",               required=True)
    p.add_argument("--fields",               required=True)
    p.add_argument("--output",               default="output.csv")
    p.add_argument("--format",               default="csv", choices=["csv","json","txt"])
    p.add_argument("--max-pages",            type=int,   default=100)
    p.add_argument("--max-links-per-page",   type=int,   default=10)
    p.add_argument("--depth",                type=int,   default=1)
    p.add_argument("--model",                default="llama3.1:8b")
    p.add_argument("--dedup-threshold",      type=float, default=0.92)
    p.add_argument(
        "--device",
        default="cuda",
        help="Device for GPU: 'cuda' (auto GPU 0), 'cuda:1' (second GPU), 'cpu'. Default: cuda",
    )
    p.add_argument(
        "--workers",
        type=int, default=4,
        help="Parallel extraction workers (more = faster, uses more VRAM). Default: 4",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ── Force GPU before anything else ───────────────────────────────────────
    global DEVICE
    if args.device.startswith("cuda"):
        device_id = int(args.device.split(":")[-1]) if ":" in args.device else 0
        DEVICE    = force_gpu(device_id)
    else:
        DEVICE = "cpu"
        console.print("  [yellow]Using CPU (pass --device cuda to use GPU)")

    console.rule("[bold green]Agentic AI Web Scraper")
    console.print(f"  Prompt  : [cyan]{args.prompt}")
    console.print(f"  Fields  : [cyan]{args.fields}")
    console.print(f"  Output  : [cyan]{args.output}  ({args.format})")
    console.print(f"  Model   : [cyan]{args.model}")
    console.print(f"  Device  : [cyan]{DEVICE.upper()}")
    console.print(f"  Workers : [cyan]{args.workers}")
    console.print()

    state: ScraperState = {
        "user_prompt":       args.prompt,
        "fields":            [f.strip() for f in args.fields.split(",")],
        "output_format":     args.format,
        "output_file":       args.output,
        "model":             args.model,
        "config": {
            "max_pages":          args.max_pages,
            "max_links_per_page": args.max_links_per_page,
            "depth":              args.depth,
            "dedup_threshold":    args.dedup_threshold,
            "extract_workers":    args.workers,
        },
        "search_queries":    [],
        "urls":              [],
        "visited_urls":      [],
        "raw_pages":         [],
        "extracted_data":    [],
        "merged_data":       [],
        "extraction_prompt": "",
        "validation_score":  1.0,
        "validation_issues": [],
        "retry_count":       0,
        "errors":            [],
    }

    graph = build_graph()
    try:
        final = graph.invoke(state)
        console.rule("[bold green]Done")
        console.print(f"  Records : [bold]{len(final['merged_data'])}")
        console.print(f"  Pages   : {len(final['raw_pages'])}")
        console.print(f"  Retries : {final['retry_count']}")
        console.print(f"  Errors  : {len(final['errors'])}")
        if final["errors"]:
            console.print("  [yellow]Errors (first 5):")
            for e in final["errors"][:5]:
                console.print(f"    • {e}")
    except KeyboardInterrupt:
        console.print("\n[red]Interrupted.")
        sys.exit(0)
    except Exception as e:
        console.print(f"\n[red bold]Fatal: {e}")
        raise


if __name__ == "__main__":
    main()