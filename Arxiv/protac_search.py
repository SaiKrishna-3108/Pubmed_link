#!/usr/bin/env python3
"""
bhai.py — Agentic AI Research Paper Collector
==============================================
Fully automated 4-agent LangGraph pipeline:
  Planner → Search → Extractor → Output

- arXiv + bioRxiv/medRxiv APIs with DuckDuckGo fallback
- LLM-driven query generation (Ollama: llama3.1:8b / mistral)
- GPU-accelerated via Ollama
- Output: CSV + XLSX with user-specified fields
- Zero manual steps

Usage:
  python bhai.py ^
    --prompt "Collect all research papers on PROTAC linker chemistry from Jan 2025" ^
    --fields serialnumber,title,linkofarticle,publisheddate ^
    --output protac_linkers_2025.xlsx --device cuda
"""

import argparse
import csv
import json
import os
import re
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from typing import Any, Dict, List, TypedDict

import requests
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langgraph.graph import StateGraph, END
from rich.console import Console
from rich.table import Table
from rich.progress import (
    Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn,
)

warnings.filterwarnings("ignore", category=ResourceWarning)
console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# GPU Setup
# ─────────────────────────────────────────────────────────────────────────────

DEVICE: str = "cpu"


def setup_device(device_arg: str = "cuda") -> str:
    """Configure GPU/CPU and Ollama environment variables."""
    global DEVICE
    if device_arg.startswith("cuda"):
        try:
            import torch
            if torch.cuda.is_available():
                dev_id = int(device_arg.split(":")[-1]) if ":" in device_arg else 0
                DEVICE = f"cuda:{dev_id}"
                name = torch.cuda.get_device_name(dev_id)
                mem = torch.cuda.get_device_properties(dev_id).total_memory // (1024 ** 2)
                console.print(
                    f"[green bold]GPU FORCED: {name} | {mem} MB VRAM | "
                    f"device={DEVICE} ✓"
                )
                os.environ["CUDA_VISIBLE_DEVICES"] = str(dev_id)
                os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                os.environ["OLLAMA_NUM_GPU"] = "99"
                os.environ["OLLAMA_GPU_LAYERS"] = "99"
                os.environ["TOKENIZERS_PARALLELISM"] = "false"
                return DEVICE
            console.print("[yellow]CUDA not available → falling back to CPU")
        except ImportError:
            console.print("[yellow]torch not installed → CPU mode")
        except Exception as e:
            console.print(f"[yellow]GPU init error: {e} → CPU mode")
    DEVICE = "cpu"
    console.print("[yellow]Using CPU mode")
    return DEVICE


def get_llm(model: str) -> OllamaLLM:
    on_gpu = DEVICE.startswith("cuda")
    return OllamaLLM(model=model, temperature=0, num_gpu=-1 if on_gpu else 0)


# ─────────────────────────────────────────────────────────────────────────────
# Shared State
# ─────────────────────────────────────────────────────────────────────────────

class PaperState(TypedDict):
    prompt: str
    fields: List[str]
    model: str
    output_file: str
    output_format: str
    config: Dict[str, Any]
    search_queries: List[str]
    raw_papers: List[Dict]
    extracted_data: List[Dict]
    errors: List[str]


# ─────────────────────────────────────────────────────────────────────────────
# Field Mapping — maps user field names to API metadata keys
# ─────────────────────────────────────────────────────────────────────────────

FIELD_ALIASES = {
    # serial number variants
    "serialnumber": "_auto_serial",
    "serial_number": "_auto_serial",
    "serialno": "_auto_serial",
    "serial_no": "_auto_serial",
    "sno": "_auto_serial",
    "s_no": "_auto_serial",
    "no": "_auto_serial",
    "#": "_auto_serial",
    # title
    "title": "title",
    "paper_title": "title",
    "papertitle": "title",
    # link / URL
    "linkofarticle": "url",
    "linkofthepaper": "url",
    "linkofarticle": "url",
    "link_of_article": "url",
    "link_of_the_paper": "url",
    "link": "url",
    "url": "url",
    "paper_url": "url",
    "paperurl": "url",
    "doi": "doi",
    # date
    "publisheddate": "published_date",
    "published_date": "published_date",
    "date_published": "published_date",
    "date": "published_date",
    "pub_date": "published_date",
    "publication_date": "published_date",
    # authors
    "authors": "authors",
    "author": "authors",
    # source/journal
    "source": "source",
    "journal": "source",
    # abstract/summary
    "abstract": "summary",
    "summary": "summary",
}


def resolve_field(user_field: str) -> str:
    """Map a user-specified field name to an internal metadata key."""
    normalized = user_field.strip().lower().replace(" ", "_").replace("-", "_")
    return FIELD_ALIASES.get(normalized, normalized)


# ─────────────────────────────────────────────────────────────────────────────
# DuckDuckGo Fallback
# ─────────────────────────────────────────────────────────────────────────────

def ddg_search(query: str, max_results: int = 30, site: str = "") -> List[Dict]:
    """Search DuckDuckGo as fallback when APIs fail."""
    search_query = f"{query} site:{site}" if site else query
    console.print(f"    [yellow]DDG fallback: {search_query!r}")
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS

        papers: List[Dict] = []
        with DDGS() as ddgs:
            results = list(ddgs.text(search_query, max_results=max_results))

        for r in results:
            url = r.get("href") or r.get("url") or ""
            if not url:
                continue
            title = (r.get("title") or "").strip()
            body = (r.get("body") or "")[:2000]
            papers.append({
                "title": title,
                "authors": "",
                "summary": body,
                "url": url,
                "published_date": "N/A",
                "paper_id": url.split("/")[-1],
                "source": f"ddg:{site or 'web'}",
                "doi": "",
            })
        console.print(f"    [green]DDG: {len(papers)} results")
        time.sleep(0.5)
        return papers
    except Exception as e:
        console.print(f"    [red]DDG error: {e}")
        return []


# ─────────────────────────────────────────────────────────────────────────────
# arXiv API + DDG Fallback
# ─────────────────────────────────────────────────────────────────────────────

class ArxivAPI:
    BASE = "http://export.arxiv.org/api/query"

    @staticmethod
    def search(query: str, max_results: int = 50) -> List[Dict]:
        """Search arXiv API. Falls back to DDG if API fails."""
        params = {
            "search_query": query,
            "start": 0,
            "max_results": min(max_results, 200),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        for attempt in range(3):
            try:
                resp = requests.get(ArxivAPI.BASE, params=params, timeout=20)
                resp.raise_for_status()
                papers = ArxivAPI._parse(resp.text)
                if papers:
                    console.print(f"    [green]arXiv API: {len(papers)} papers")
                    return papers
                # Empty result — try DDG
                break
            except Exception as e:
                if attempt == 2:
                    console.print(f"    [yellow]arXiv API failed: {e}")
                time.sleep(2 * (attempt + 1))

        # Fallback to DDG
        ddg_papers = ddg_search(query, max_results // 2, "arxiv.org")
        if ddg_papers:
            ddg_papers = ArxivAPI.enrich_dates(ddg_papers)
        return ddg_papers

    @staticmethod
    def _parse(xml_data: str) -> List[Dict]:
        papers = []
        try:
            root = ET.fromstring(xml_data)
        except ET.ParseError:
            return papers

        ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
        for entry in root.findall("atom:entry", ns):
            try:
                title = (entry.findtext("atom:title", "", ns) or "").strip().replace("\n", " ")
                summary = (entry.findtext("atom:summary", "", ns) or "").strip().replace("\n", " ")
                if not title:
                    continue

                authors = []
                for a in entry.findall("atom:author", ns):
                    name = (a.findtext("atom:name", "", ns) or "").strip()
                    if name:
                        authors.append(name)

                published = (entry.findtext("atom:published", "", ns) or "")[:10]
                pid_full = entry.findtext("atom:id", "", ns) or ""
                paper_id = pid_full.split("/abs/")[-1] if "/abs/" in pid_full else pid_full.rsplit("/", 1)[-1]
                doi_elem = entry.find("arxiv:doi", ns)
                doi = doi_elem.text if doi_elem is not None else ""

                papers.append({
                    "title": title,
                    "authors": ", ".join(authors[:6]),
                    "summary": summary[:1500],
                    "url": f"https://arxiv.org/abs/{paper_id}",
                    "published_date": published,
                    "paper_id": paper_id,
                    "source": "arXiv",
                    "doi": doi,
                })
            except Exception:
                continue
        return papers

    @staticmethod
    def enrich_dates(papers: List[Dict]) -> List[Dict]:
        """For DDG-sourced arXiv papers with N/A dates, fetch real dates from arXiv API."""
        id_map: Dict[str, List[Dict]] = {}
        for p in papers:
            url = p.get("url", "")
            if "arxiv.org" not in url:
                continue
            if p.get("published_date") and p["published_date"] != "N/A":
                continue
            m = re.search(r"/(abs|pdf)/([0-9]{4}\.[0-9]{4,5}(v[0-9]+)?)", url)
            if m:
                id_map.setdefault(m.group(2), []).append(p)

        if not id_map:
            return papers

        try:
            id_query = " OR ".join(f"id:{aid}" for aid in list(id_map.keys())[:20])
            resp = requests.get(ArxivAPI.BASE, params={
                "search_query": id_query,
                "max_results": len(id_map),
            }, timeout=20)
            resp.raise_for_status()
            meta = ArxivAPI._parse(resp.text)
            meta_by_id = {m["paper_id"]: m for m in meta}
            for pid, plist in id_map.items():
                if pid in meta_by_id:
                    date = meta_by_id[pid].get("published_date", "")
                    for p in plist:
                        p["published_date"] = date
        except Exception:
            pass
        return papers


# ─────────────────────────────────────────────────────────────────────────────
# bioRxiv API (direct + EuropePMC) + DDG Fallback
# ─────────────────────────────────────────────────────────────────────────────

class BioRxivAPI:
    DIRECT_API = "https://api.biorxiv.org/details"
    EPMC_API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

    @staticmethod
    def search(query: str, max_results: int = 50) -> List[Dict]:
        """Search bioRxiv via direct API + EuropePMC. Falls back to DDG."""
        papers = []

        # 1. Try direct bioRxiv REST API (date-range based)
        try:
            direct = BioRxivAPI._search_direct(query, max_results)
            papers.extend(direct)
            console.print(f"    [green]bioRxiv direct API: {len(direct)} papers")
        except Exception as e:
            console.print(f"    [yellow]bioRxiv direct API failed: {e}")

        # 2. Supplement with EuropePMC
        if len(papers) < max_results // 2:
            try:
                epmc = BioRxivAPI._search_epmc(query, max_results)
                papers.extend(epmc)
                console.print(f"    [green]EuropePMC: +{len(epmc)} papers")
            except Exception as e:
                console.print(f"    [yellow]EuropePMC failed: {e}")

        # 3. DDG fallback if both APIs returned nothing
        if not papers:
            ddg_papers = ddg_search(query, max_results // 2, "biorxiv.org")
            papers.extend(ddg_papers)

        return papers

    @staticmethod
    def _search_direct(query: str, max_results: int = 50) -> List[Dict]:
        """bioRxiv direct REST API (date-range + keyword filter)."""
        papers = []
        end_date = datetime.now().strftime("%Y-%m-%d")
        start_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        term_words = [w.lower() for w in query.split() if len(w) > 2]

        cursor = 0
        while len(papers) < max_results:
            api_url = f"{BioRxivAPI.DIRECT_API}/biorxiv/{start_date}/{end_date}/{cursor}"
            for attempt in range(3):
                try:
                    resp = requests.get(api_url, timeout=25)
                    resp.raise_for_status()
                    data = resp.json()
                    break
                except Exception:
                    if attempt == 2:
                        return papers
                    time.sleep(2 * (attempt + 1))
            else:
                break

            messages = data.get("messages", [{}])
            total = int(messages[0].get("total", 0)) if messages else 0
            collection = data.get("collection", [])
            if not collection:
                break

            for item in collection:
                title = (item.get("title") or "").strip()
                abstract = (item.get("abstract") or "").strip()
                combined = (title + " " + abstract).lower()
                if term_words and not any(w in combined for w in term_words):
                    continue
                if len(abstract) < 30:
                    continue

                authors = (item.get("authors") or "").strip()
                author_list = [a.strip() for a in authors.split(";") if a.strip()][:6]
                doi = item.get("doi", "")

                papers.append({
                    "title": title,
                    "authors": ", ".join(author_list),
                    "summary": abstract[:1500],
                    "url": f"https://www.biorxiv.org/content/{doi}v1" if doi else "",
                    "published_date": item.get("date", ""),
                    "paper_id": doi,
                    "source": "bioRxiv",
                    "doi": doi,
                })
                if len(papers) >= max_results:
                    break

            cursor += len(collection)
            if cursor >= total:
                break
            time.sleep(1)

        return papers

    @staticmethod
    def _search_epmc(query: str, max_results: int = 50) -> List[Dict]:
        """EuropePMC — indexes bioRxiv/medRxiv preprints."""
        epmc_query = f'{query} AND (SRC:"PPR" OR JOURNAL:"bioRxiv" OR JOURNAL:"medRxiv")'
        params = {
            "query": epmc_query,
            "format": "json",
            "resultType": "core",
            "pageSize": min(max_results, 100),
            "sortBy": "date",
        }
        resp = requests.get(BioRxivAPI.EPMC_API, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()

        papers = []
        for item in data.get("resultList", {}).get("result", []):
            title = (item.get("title") or "").strip()
            abstract = (item.get("abstractText") or "").strip()
            if not title or len(abstract) < 50:
                continue

            authors = item.get("authorString", "")
            pub_date = item.get("firstPublicationDate") or item.get("pubYear", "")
            if isinstance(pub_date, str) and len(pub_date) > 10:
                pub_date = pub_date[:10]
            doi = item.get("doi", "")
            journal = item.get("journalTitle", "Preprint")

            if "10.1101" in doi:
                srv = "biorxiv" if "biorxiv" in journal.lower() else "medrxiv"
                url = f"https://www.{srv}.org/content/{doi}v1"
            elif doi:
                url = f"https://doi.org/{doi}"
            else:
                epub_id = item.get("id", "") or item.get("pmcid", "")
                url = f"https://europepmc.org/article/PREPRINT/{epub_id}" if epub_id else ""

            papers.append({
                "title": title,
                "authors": authors[:200],
                "summary": abstract[:1500],
                "url": url,
                "published_date": str(pub_date),
                "paper_id": doi or item.get("id", ""),
                "source": journal,
                "doi": doi,
            })
        return papers


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def safe_json_parse(text: str, expect_array: bool = False):
    """Extract JSON from LLM output (handles markdown fences)."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    if expect_array:
        m = re.search(r"\[.*\]", text, re.DOTALL)
    else:
        m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return [] if expect_array else {}


def extract_date_range(prompt: str):
    """Try to extract a date range from the user prompt for filtering."""
    now = datetime.now()
    prompt_lower = prompt.lower()

    # Look for "from <month> <year>" or "since <month> <year>" patterns
    month_names = {
        "january": 1, "february": 2, "march": 3, "april": 4,
        "may": 5, "june": 6, "july": 7, "august": 8,
        "september": 9, "october": 10, "november": 11, "december": 12,
        "jan": 1, "feb": 2, "mar": 3, "apr": 4,
        "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    }

    start_date = None
    for pattern in [
        r"(?:from|since|after)\s+(\w+)\s+(\d{4})",
        r"(\w+)\s+(\d{4})\s+to\s+",
        r"published\s+(?:from|since|after)\s+(\w+)\s+(\d{4})",
    ]:
        m = re.search(pattern, prompt_lower)
        if m:
            month_str, year_str = m.group(1), m.group(2)
            month = month_names.get(month_str)
            if month and 2020 <= int(year_str) <= now.year + 1:
                start_date = datetime(int(year_str), month, 1)
                break

    # Look for standalone year like "2025"
    if not start_date:
        m = re.search(r"\b(202[0-9])\b", prompt_lower)
        if m:
            start_date = datetime(int(m.group(1)), 1, 1)

    return start_date


def clean_url(url: str) -> str:
    """Strip markdown artifacts from URLs."""
    if not url:
        return ""
    m = re.search(r"\((https?://[^\s)]+)\)", url)
    if m:
        return m.group(1)
    m = re.search(r"(https?://[^\s\]]+)", url)
    if m:
        return m.group(1)
    return url.strip()


# ─────────────────────────────────────────────────────────────────────────────
# AGENT 1 — Planner (LLM generates search queries)
# ─────────────────────────────────────────────────────────────────────────────

def planner_agent(state: PaperState) -> PaperState:
    console.rule("[bold blue]Agent 1 · Planner")
    console.print(f"  Prompt: [cyan]{state['prompt']}")

    llm = get_llm(state["model"])
    prompt = PromptTemplate.from_template(
        """You generate search queries for academic preprint servers (arXiv + bioRxiv).

User request:
{prompt}

Instructions:
- Generate 3-5 SHORT keyword queries (3-8 words each) that capture the user's intent.
- Queries should work well with arXiv and bioRxiv search APIs.
- Include year if mentioned in the request.
- No filler phrases, just core keywords.

Return ONLY a JSON array of strings, e.g.:
["PROTAC linker chemistry 2025", "PROTAC linker design optimization", "proteolysis targeting chimera linker"]"""
    )
    chain = prompt | llm

    try:
        resp = chain.invoke({"prompt": state["prompt"]})
        queries = safe_json_parse(resp, expect_array=True)
        if isinstance(queries, list) and queries:
            queries = [q for q in queries if isinstance(q, str) and len(q.strip()) > 3]
    except Exception as e:
        console.print(f"  [yellow]LLM query generation failed: {e}")
        queries = []

    # Fallback: extract keywords from prompt
    if not queries:
        # Remove common stop words and build queries
        stop = {"collect", "all", "research", "papers", "preprints", "published",
                "from", "to", "present", "that", "specifically", "focus", "on",
                "and", "the", "a", "an", "in", "of", "for", "with"}
        words = [w for w in state["prompt"].split() if w.lower() not in stop and len(w) > 2]
        base = " ".join(words[:6])
        queries = [base]
        if len(words) > 4:
            queries.append(" ".join(words[:4]))

    console.print(f"  Search Queries: [cyan]{queries}")
    state["search_queries"] = queries[:5]
    return state


# ─────────────────────────────────────────────────────────────────────────────
# AGENT 2 — Search (arXiv + bioRxiv APIs with DDG fallback)
# ─────────────────────────────────────────────────────────────────────────────

def search_agent(state: PaperState) -> PaperState:
    console.rule("[bold blue]Agent 2 · Search & Fetch")
    queries = state["search_queries"]
    max_per_q = state["config"].get("max_results_per_query", 30)
    all_papers: List[Dict] = []

    with Progress(
        SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
        BarColumn(), TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(), console=console,
    ) as progress:
        total_searches = len(queries) * 2  # arXiv + bioRxiv per query
        task = progress.add_task("Searching sources...", total=total_searches)

        # arXiv
        for q in queries:
            progress.update(task, description=f"arXiv: {q[:40]}...")
            papers = ArxivAPI.search(q, max_per_q)
            all_papers.extend(papers)
            progress.advance(task)
            time.sleep(0.5)

        # bioRxiv
        for q in queries:
            progress.update(task, description=f"bioRxiv: {q[:40]}...")
            papers = BioRxivAPI.search(q, max_per_q)
            all_papers.extend(papers)
            progress.advance(task)
            time.sleep(0.5)

    # Dedup by title (case-insensitive)
    seen_titles = set()
    unique: List[Dict] = []
    for p in all_papers:
        title_key = p.get("title", "").strip().lower()
        if title_key and title_key not in seen_titles:
            seen_titles.add(title_key)
            unique.append(p)

    # Date filtering based on prompt
    start_date = extract_date_range(state["prompt"])
    if start_date:
        filtered = []
        for p in unique:
            pd = p.get("published_date", "")
            if pd and pd != "N/A":
                try:
                    paper_date = datetime.strptime(pd[:10], "%Y-%m-%d")
                    if paper_date >= start_date:
                        filtered.append(p)
                        continue
                except (ValueError, TypeError):
                    pass
                try:
                    paper_date = datetime.strptime(pd[:7], "%Y-%m")
                    if paper_date >= start_date:
                        filtered.append(p)
                        continue
                except (ValueError, TypeError):
                    pass
            # Keep papers with unknown dates (might be relevant)
            if not pd or pd == "N/A":
                filtered.append(p)

        console.print(
            f"  Date filter (>= {start_date.strftime('%Y-%m-%d')}): "
            f"{len(unique)} → [bold]{len(filtered)}"
        )
        unique = filtered

    console.print(f"  Total unique papers: [bold]{len(unique)}")
    state["raw_papers"] = unique
    return state


# ─────────────────────────────────────────────────────────────────────────────
# AGENT 3 — Extractor (direct metadata mapping, no LLM needed)
# ─────────────────────────────────────────────────────────────────────────────

def extractor_agent(state: PaperState) -> PaperState:
    console.rule("[bold blue]Agent 3 · Extractor")
    papers = state["raw_papers"]

    if not papers:
        console.print("  [red]No papers to extract")
        state["extracted_data"] = []
        return state

    user_fields = state["fields"]
    field_map = {uf: resolve_field(uf) for uf in user_fields}
    results: List[Dict] = []

    for idx, paper in enumerate(papers, 1):
        record = {}
        for user_field, internal_key in field_map.items():
            if internal_key == "_auto_serial":
                record[user_field] = str(idx)
            elif internal_key == "url":
                record[user_field] = clean_url(paper.get("url", ""))
            elif internal_key in paper:
                record[user_field] = str(paper[internal_key]).strip()
            else:
                record[user_field] = ""
        results.append(record)

    console.print(f"  Extracted [bold]{len(results)}[/bold] records with fields: {user_fields}")
    state["extracted_data"] = results
    return state


# ─────────────────────────────────────────────────────────────────────────────
# AGENT 4 — Output (CSV + XLSX)
# ─────────────────────────────────────────────────────────────────────────────

def output_agent(state: PaperState) -> PaperState:
    console.rule("[bold blue]Agent 4 · Output")
    data = state["extracted_data"]
    if not data:
        console.print("  [red]No data to save")
        return state

    out_file = state["output_file"]
    fields = state["fields"]
    os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)

    # Always write CSV
    csv_path = out_file if out_file.endswith(".csv") else re.sub(r"\.xlsx$", ".csv", out_file)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data)
    console.print(f"  [green]CSV saved: {csv_path} ({len(data)} records)")

    # Write XLSX if requested
    if out_file.endswith(".xlsx"):
        try:
            import openpyxl
            from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Research Papers"

            # Header styling
            header_fill = PatternFill(start_color="4F46E5", end_color="4F46E5", fill_type="solid")
            header_font = Font(bold=True, color="FFFFFF", size=11)
            thin_border = Border(
                left=Side(style="thin"), right=Side(style="thin"),
                top=Side(style="thin"), bottom=Side(style="thin"),
            )

            for col, field in enumerate(fields, 1):
                cell = ws.cell(row=1, column=col, value=field)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")
                cell.border = thin_border

            # Data rows
            for r_idx, row in enumerate(data, 2):
                for c_idx, field in enumerate(fields, 1):
                    cell = ws.cell(row=r_idx, column=c_idx, value=row.get(field, ""))
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
                    cell.border = thin_border

            # Auto-width columns
            for col_cells in ws.columns:
                max_len = max(len(str(c.value or "")) for c in col_cells)
                ws.column_dimensions[col_cells[0].column_letter].width = min(max_len + 4, 65)

            wb.save(out_file)
            console.print(f"  [green]XLSX saved: {out_file} ({len(data)} records)")
        except ImportError:
            console.print("  [yellow]openpyxl not installed → XLSX skipped (CSV still saved)")
        except Exception as e:
            state["errors"].append(f"XLSX write error: {e}")
            console.print(f"  [red]XLSX error: {e}")

    # Preview table
    console.print()
    preview_count = min(8, len(data))
    table = Table(
        title=f"Preview — {preview_count} of {len(data)} records",
        show_lines=True, title_style="bold green",
    )
    for f in fields:
        table.add_column(f, max_width=45, overflow="fold")
    for row in data[:preview_count]:
        table.add_row(*[str(row.get(f, ""))[:43] for f in fields])
    console.print(table)

    return state


# ─────────────────────────────────────────────────────────────────────────────
# LangGraph Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(PaperState)
    g.add_node("planner", planner_agent)
    g.add_node("search", search_agent)
    g.add_node("extractor", extractor_agent)
    g.add_node("output", output_agent)

    g.set_entry_point("planner")
    g.add_edge("planner", "search")
    g.add_edge("search", "extractor")
    g.add_edge("extractor", "output")
    g.add_edge("output", END)
    return g.compile()


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="bhai",
        description="Agentic AI Research Paper Collector (arXiv + bioRxiv + DDG fallback)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python bhai.py --prompt "PROTAC linker chemistry papers 2025" ^
    --fields serialnumber,title,linkofarticle,publisheddate ^
    --output protac_linkers_2025.xlsx --device cuda

  python bhai.py --prompt "transformer architectures for NLP 2024" ^
    --fields serialnumber,title,url,date,authors ^
    --output transformers.csv --model mistral
""",
    )
    p.add_argument("--prompt", required=True, help="Research query / topic description")
    p.add_argument("--fields", required=True, help="Comma-separated output fields")
    p.add_argument("--output", default="output.csv", help="Output file (.csv or .xlsx)")
    p.add_argument("--model", default="llama3.1:8b", help="Ollama model name")
    p.add_argument("--device", default="cuda", help="cuda, cuda:0, cuda:1, or cpu")
    p.add_argument("--max-results", type=int, default=30, help="Max results per query per source")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_device(args.device)

    fields = [f.strip() for f in args.fields.split(",") if f.strip()]
    output_format = "xlsx" if args.output.endswith(".xlsx") else "csv"

    console.rule("[bold green]Agentic AI Research Paper Collector")
    console.print(f"  Prompt  : [cyan]{args.prompt}")
    console.print(f"  Fields  : [cyan]{fields}")
    console.print(f"  Output  : [cyan]{args.output} ({output_format.upper()})")
    console.print(f"  Model   : [cyan]{args.model}")
    console.print(f"  Device  : [cyan]{DEVICE.upper()}")
    console.print()

    state: PaperState = {
        "prompt": args.prompt,
        "fields": fields,
        "model": args.model,
        "output_file": args.output,
        "output_format": output_format,
        "config": {
            "max_results_per_query": args.max_results,
        },
        "search_queries": [],
        "raw_papers": [],
        "extracted_data": [],
        "errors": [],
    }

    graph = build_graph()
    try:
        final = graph.invoke(state)
        console.rule("[bold green]✓ Workflow Complete")
        console.print(f"  Papers found  : [bold]{len(final['raw_papers'])}")
        console.print(f"  Records saved : [bold]{len(final['extracted_data'])}")
        if final["errors"]:
            console.print(f"  Warnings      : {len(final['errors'])}")
            for e in final["errors"][:3]:
                console.print(f"    • {e}")
    except KeyboardInterrupt:
        console.print("\n[red]Interrupted by user.")
        sys.exit(0)
    except Exception as e:
        console.print(f"\n[red bold]Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()