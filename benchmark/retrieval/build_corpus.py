"""Download the abstracts listed in corpus_pmids.txt and check them against the frozen corpus.

The abstracts are under copyright, so the repo holds only their PMIDs. This writes
corpus.json (git-ignored) and compares its hash with the one recorded in PROTOCOL.md.
PubMed records can be corrected over time, so a later download may not match exactly.

    python benchmark/retrieval/build_corpus.py
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
ODD_SPACES = re.compile("[\u2000-\u200a\u202f\u00a0]")
BATCH = 200


def fetch(pmids: list[str], attempts: int = 5) -> ET.Element:
    """Fetch one batch of PubMed records, retrying with backoff."""
    data = urllib.parse.urlencode({"db": "pubmed", "retmode": "xml", "id": ",".join(pmids)}).encode()
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(EFETCH, data=data, timeout=60) as resp:
                return ET.fromstring(resp.read())
        except (OSError, ET.ParseError):
            if attempt == attempts - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def clean(text: str) -> str:
    """Decode HTML entities and collapse all whitespace to single spaces."""
    return " ".join(ODD_SPACES.sub(" ", html.unescape(text)).split())


def parse(article: ET.Element) -> dict:
    """Return one record's PMID, title and abstract, keeping section labels."""
    citation = article.find("MedlineCitation")
    sections = []
    for section in citation.findall("Article/Abstract/AbstractText"):
        label = section.get("Label")
        text = "".join(section.itertext())
        sections.append(f"{label}: {text}" if label else text)
    return {
        "pmid": citation.findtext("PMID"),
        "title": clean("".join(citation.find("Article/ArticleTitle").itertext())),
        "text": clean(" ".join(sections)),
    }


def corpus_hash(records: list[dict]) -> str:
    """Hash every PMID and abstract, in PMID order."""
    lines = [f"{r['pmid']}\t{r['text']}" for r in records]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def main() -> None:
    pmids = (HERE / "corpus_pmids.txt").read_text(encoding="utf-8").split()
    records = []
    for i in range(0, len(pmids), BATCH):
        records += [parse(a) for a in fetch(pmids[i : i + BATCH]).findall("PubmedArticle")]
        time.sleep(0.4)  # NCBI allows 3 requests a second without a key
    records.sort(key=lambda r: int(r["pmid"]))

    missing = set(pmids) - {r["pmid"] for r in records if r["text"]}
    if missing:
        raise SystemExit(f"No abstract returned for {len(missing)} PMIDs: {sorted(missing)[:10]}")

    out = HERE / "corpus.json"
    out.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    digest = corpus_hash(records)
    print(f"Wrote {len(records)} abstracts to {out.name}\nSHA-256 {digest}")
    if digest in (HERE / "PROTOCOL.md").read_text(encoding="utf-8"):
        print("Matches the frozen corpus.")
    else:
        print("WARNING: does not match the hash in PROTOCOL.md.")


if __name__ == "__main__":
    main()
