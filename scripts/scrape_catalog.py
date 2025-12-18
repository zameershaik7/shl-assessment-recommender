"""
scrape_catalog.py

Goal:
- Create data/shl_catalog.csv with at least these columns:
  - name
  - url

It tries two steps:
1) Automatically download and parse the "Individual Test Solutions" table.
2) If SHL blocks the request (403), you can save the page HTML manually and
   run the parser on that saved file.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Dict

import requests
from bs4 import BeautifulSoup


CATALOG_URL = "https://www.shl.com/products/product-catalog/"

# Paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
OUTPUT_PATH = DATA_DIR / "shl_catalog.csv"
# Optional: if automatic download fails, you can save HTML from the browser to this file.
LOCAL_HTML_PATH = DATA_DIR / "product_catalog.html"


# --------------- HTML FETCHING ---------------

def fetch_catalog_html() -> str:
    """
    Try to download the SHL product catalog HTML.
    Uses a browser-like User-Agent to reduce 403 errors.
    Raises HTTPError if the request fails.
    """
    print(f"[INFO] Downloading catalog page from {CATALOG_URL} ...")

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }

    response = requests.get(CATALOG_URL, headers=headers, timeout=30)
    response.raise_for_status()  # will raise HTTPError on 403, 404, etc.
    print("[INFO] Download complete.")
    return response.text


def load_html_from_local_file() -> str:
    """
    Load HTML from data/product_catalog.html if it exists.
    This is the fallback if automatic downloading fails:
    - Open CATALOG_URL in your browser
    - Right-click page -> 'View page source'
    - Ctrl+A, Ctrl+C
    - Paste into data/product_catalog.html
    Then run this script again.
    """
    if not LOCAL_HTML_PATH.exists():
        raise FileNotFoundError(
            f"[ERROR] Could not download HTML and {LOCAL_HTML_PATH} does not exist.\n"
            f"To use the fallback mode:\n"
            f"1) Open {CATALOG_URL} in your browser.\n"
            f"2) Right-click -> View page source.\n"
            f"3) Select all (Ctrl+A), copy, and paste into:\n"
            f"   {LOCAL_HTML_PATH}\n"
            f"4) Save the file, then run this script again."
        )

    print(f"[INFO] Loading HTML from local file: {LOCAL_HTML_PATH}")
    return LOCAL_HTML_PATH.read_text(encoding="utf-8")


# --------------- PARSING ---------------

def parse_individual_test_solutions(html: str) -> List[Dict[str, str]]:
    """
    Parse the HTML and extract "Individual Test Solutions" with names and URLs.

    Strategy:
    - Find the text node containing "Individual Test Solutions".
    - Go up to find the nearest table or section that contains rows.
    - For each row, extract:
        name = text of the first <a> tag
        url  = href of that <a> tag (absolute)
    """
    soup = BeautifulSoup(html, "html.parser")

    # Find the string "Individual Test Solutions" anywhere in the page
    header_text = soup.find(
        string=lambda t: isinstance(t, str) and "Individual Test Solutions" in t
    )
    if not header_text:
        print("[WARN] Could not find 'Individual Test Solutions' text in the page.")
        return []

    # Try to find the parent table first
    table = header_text.find_parent("table")
    if table is None:
        print("[WARN] Could not find a <table> ancestor for the header.")
        # Fallback: look at the next siblings after the header's parent to find a table
        parent = header_text.find_parent()
        table = parent.find_next("table") if parent else None

    if table is None:
        print("[ERROR] Could not locate the table for Individual Test Solutions.")
        return []

    rows: List[Dict[str, str]] = []

    # Skip header row; assume the first <tr> is header
    for tr in table.find_all("tr")[1:]:
        cells = tr.find_all("td")
        if not cells:
            continue

        # First cell should contain the name and link
        first_cell = cells[0]
        link = first_cell.find("a")
        if not link or not link.get("href"):
            continue

        name = link.get_text(strip=True)
        href = link.get("href", "").strip()
        if not href:
            continue
        if not href.startswith("http"):
            href = "https://www.shl.com" + href

        rows.append(
            {
                "name": name,
                "url": href,
            }
        )

    print(f"[INFO] Extracted {len(rows)} rows from Individual Test Solutions table.")
    return rows


# --------------- CSV SAVING ---------------

def save_to_csv(rows: List[Dict[str, str]]) -> None:
    """
    Save extracted rows to data/shl_catalog.csv with columns: name,url
    """
    if not rows:
        raise ValueError("[ERROR] No rows to save. Aborting CSV creation.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Saving {len(rows)} rows to {OUTPUT_PATH}")

    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "url"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print("[INFO] CSV saved successfully.")


# --------------- MAIN ENTRY POINT ---------------

def main():
    # Step 1: Try automatic download
    try:
        html = fetch_catalog_html()
    except requests.HTTPError as e:
        print(f"[WARN] HTTP error while downloading catalog: {e}")
        print("[WARN] Trying fallback: local HTML file instead...")
        html = load_html_from_local_file()

    # Step 2: Parse Individual Test Solutions
    rows = parse_individual_test_solutions(html)
    if not rows:
        print("[ERROR] Parsing produced 0 rows. "
              "You may need to adjust parse_individual_test_solutions() "
              "after inspecting the HTML structure.")
        return

    # Step 3: Save to CSV
    save_to_csv(rows)


if __name__ == "__main__":
    main()
