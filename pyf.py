#!/usr/bin/env python3
"""
Download ~500 full-text articles from two scientific fields using CORE API v3.

Usage:
    pip install requests tqdm
    export CORE_API_KEY="your_api_key_here"
    python download_core_articles.py

Get a free API key at: https://core.ac.uk/services/api
"""

import os
import json
import time
import random
import logging
import argparse
from pathlib import Path

import requests
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration — edit these to choose your two fields and other settings
# ---------------------------------------------------------------------------

FIELDS = [
    {
        "name": "neuroscience",
        # CORE query syntax: Elasticsearch-style boolean queries
        # _exists_:fullText ensures we only match papers that have full text
        "query": "neuroscience AND _exists_:fullText",
        "year_from": 2000,
        "year_to": 2024,
        "target": 1000,
    },
    {
        "name": "group_theory",
        "query": "group theory AND _exists_:fullText",
        "year_from": 2000,
        "year_to": 2024,
        "target": 1000,
    },
]

# Output directory structure: output_dir/<field_name>/<id>.json
OUTPUT_DIR = Path("core_articles")

# CORE API settings
API_BASE = "https://api.core.ac.uk/v3"
PAGE_SIZE = 100          # max allowed per request
RATE_LIMIT_DELAY = 1.0   # seconds between requests (be polite; free tier ~10 req/s)
MAX_RETRIES = 5
RETRY_BACKOFF = 2.0      # exponential backoff base in seconds

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("download_core.log"),
    ],
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def get_api_key() -> str:
    key = os.environ.get("CORE_API_KEY", "").strip()
    if not key:
        raise SystemExit(
            "ERROR: Set the CORE_API_KEY environment variable.\n"
            "Get a free key at https://core.ac.uk/services/api"
        )
    return key


def make_session(api_key: str) -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    })
    return s


def api_get(session: requests.Session, endpoint: str, params: dict) -> dict:
    """GET with exponential-backoff retry on 429 / 5xx."""
    url = f"{API_BASE}/{endpoint}"
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.get(url, params=params, timeout=30)
            if resp.status_code == 200:
                return resp.json()
            elif resp.status_code == 429:
                wait = RETRY_BACKOFF ** attempt
                log.warning("Rate limited (429). Waiting %.1fs …", wait)
                time.sleep(wait)
            elif resp.status_code in (500, 502, 503, 504):
                wait = RETRY_BACKOFF ** attempt
                log.warning("Server error %d. Waiting %.1fs …", resp.status_code, wait)
                log.warning("Response body: %s", resp.text)  # <-- add this
                time.sleep(wait)
            else:
                log.error("Unexpected status %d for %s: %s", resp.status_code, url, resp.text[:300])
                resp.raise_for_status()
        except requests.exceptions.RequestException as exc:
            wait = RETRY_BACKOFF ** attempt
            log.warning("Request error (attempt %d/%d): %s. Retrying in %.1fs …",
                        attempt, MAX_RETRIES, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"Failed to fetch {url} after {MAX_RETRIES} attempts")


# ---------------------------------------------------------------------------
# Core download logic
# ---------------------------------------------------------------------------

def build_query(field_cfg: dict) -> str:
    # No year range here — just the search terms
    return field_cfg["query"]



def fetch_page(session: requests.Session, query: str, offset: int, field_cfg: dict) -> dict:
    params = {
        "q": query,
        "limit": PAGE_SIZE,
        "offset": offset,
        "yearFrom": field_cfg["year_from"],   # separate params
        "yearTo": field_cfg["year_to"],
        "fields": "id,title,authors,yearPublished,doi,abstract,fullText,sourceFulltextUrls,publisher,journals",
    }
    return api_get(session, "search/works", params)


def total_hits(session: requests.Session, query: str, field_cfg: dict) -> int:
    """Quick probe to find total result count."""
    data = fetch_page(session, query, offset=0, field_cfg=field_cfg)
    return data.get("totalHits", 0)


def random_offsets(total: int, target: int, page_size: int) -> list[int]:
    """
    Generate a list of random page offsets so we sample across the full date range
    rather than just taking the first N results.

    CORE caps deep pagination at offset 10 000, so we clamp there.
    """
    max_offset = min(total - page_size, 5_000 - page_size)
    if max_offset <= 0:
        return [0]

    # How many pages do we need to collect 'target' articles?
    pages_needed = -(-target // page_size)  # ceiling division
    max_pages = (max_offset // page_size) + 1

    if pages_needed >= max_pages:
        # Not enough diversity — just take every page
        return list(range(0, max_offset + 1, page_size))

    chosen = random.sample(range(0, max_offset + 1, page_size), pages_needed)
    return sorted(chosen)


def has_full_text(article: dict) -> bool:
    ft = article.get("fullText")
    return isinstance(ft, str) and len(ft.strip()) > 200  # skip near-empty stubs


def save_article(article: dict, out_dir: Path) -> bool:
    """Save a single article as JSON. Returns True if newly saved."""
    article_id = article.get("id")
    if not article_id:
        return False
    out_path = out_dir / f"{article_id}.json"
    if out_path.exists():
        return False  # already downloaded
    out_path.write_text(json.dumps(article, ensure_ascii=False, indent=2), encoding="utf-8")
    return True


def download_field(session: requests.Session, field_cfg: dict, output_root: Path):
    name = field_cfg["name"]
    target = field_cfg["target"]
    query = build_query(field_cfg)

    out_dir = output_root / name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Count already-downloaded articles (resume support)
    existing = list(out_dir.glob("*.json"))
    already_have = len(existing)
    log.info("[%s] Already downloaded: %d / %d", name, already_have, target)
    if already_have >= target:
        log.info("[%s] Target reached. Skipping.", name)
        return

    log.info("[%s] Querying CORE: %s", name, query)
    total = total_hits(session, query, field_cfg)
    log.info("[%s] Total matching works in CORE: %d", name, total)

    if total == 0:
        log.error("[%s] No results. Check your query.", name)
        return

    still_needed = target - already_have
    offsets = random_offsets(total, still_needed * 2, PAGE_SIZE)  # fetch 2x buffer for filtering
    random.shuffle(offsets)  # extra randomness in fetch order

    collected = already_have
    pbar = tqdm(total=target, initial=already_have, desc=name, unit="articles")

    for offset in offsets:
        if collected >= target:
            break
        try:
            data = fetch_page(session, query, offset, field_cfg)
        except RuntimeError as exc:
            log.error("[%s] Skipping offset %d: %s", name, offset, exc)
            time.sleep(RATE_LIMIT_DELAY)
            continue

        results = data.get("results", [])
        for article in results:
            if collected >= target:
                break
            if not has_full_text(article):
                continue
            if save_article(article, out_dir):
                collected += 1
                pbar.update(1)

        time.sleep(RATE_LIMIT_DELAY)

    pbar.close()

    final_count = len(list(out_dir.glob("*.json")))
    log.info("[%s] Done. Articles saved: %d", name, final_count)

    if final_count < target:
        log.warning(
            "[%s] Only %d / %d collected. The query may not have enough full-text results. "
            "Try broadening the query or lowering the target.",
            name, final_count, target
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Download full-text articles from CORE API v3")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR),
                        help="Directory to save articles (default: ./core_articles)")
    parser.add_argument("--seed", type=int, default=123,
                        help="Random seed for reproducibility (default: 42)")
    args = parser.parse_args()

    random.seed(args.seed)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    api_key = "not gonna happen"
    session = make_session(api_key)

    log.info("Starting download. Output: %s", output_root.resolve())
    log.info("Fields to download: %s", [f["name"] for f in FIELDS])

    for field_cfg in FIELDS:
        log.info("=" * 60)
        download_field(session, field_cfg, output_root)

    log.info("=" * 60)
    log.info("All done.")

    # Summary
    for field_cfg in FIELDS:
        name = field_cfg["name"]
        count = len(list((output_root / name).glob("*.json")))
        log.info("  %-30s  %d articles", name, count)


if __name__ == "__main__":
    main()