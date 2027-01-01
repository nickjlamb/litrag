"""Run the retrieval systems in PROTOCOL.md and save each one's top 20 per question.

Embeddings are cached in cache/ (git-ignored) as they are made, so an interrupted run
picks up where it stopped. No scores are printed: results stay blind until labelling is done.

    python benchmark/retrieval/run_systems.py --systems A B C D    # local, no key
    python benchmark/retrieval/run_systems.py --systems E F        # needs VOYAGE_API_KEY
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CACHE, OUT = HERE / "cache", HERE / "rankings"
sys.path.insert(0, str(ROOT))

TOP = 20
BM25_K1, BM25_B = 1.5, 0.75
MEDCPT = "ncbi/MedCPT-{}-Encoder"
VOYAGE_EMBED, VOYAGE_RERANK = "voyage-4-large", "rerank-3"
VOYAGE_BATCH = 8  # abstracts per request; without a card the limit is 10,000 tokens a minute


def load() -> tuple[list[dict], list[dict]]:
    """Load the questions and corpus, refusing to run if either differs from the protocol."""
    from build_corpus import corpus_hash

    protocol = (HERE / "PROTOCOL.md").read_text(encoding="utf-8")
    question_file = HERE / "questions.csv"
    corpus = json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))
    if hashlib.sha256(question_file.read_bytes()).hexdigest() not in protocol:
        raise SystemExit("questions.csv does not match PROTOCOL.md")
    if corpus_hash(corpus) not in protocol:
        raise SystemExit("corpus.json does not match PROTOCOL.md")
    with question_file.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh)), corpus


def cached(name: str, texts: list[str], embed, batch: int) -> np.ndarray:
    """Embed ``texts`` in batches, saving each batch so a stopped run can resume."""
    folder = CACHE / name
    folder.mkdir(parents=True, exist_ok=True)
    parts = []
    for i in range(0, len(texts), batch):
        path = folder / f"{i:05d}.npy"
        if not path.exists():
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, np.asarray(embed(texts[i : i + batch]), dtype=np.float32))
            os.replace(tmp, path)
            print(f"  {name}: {min(i + batch, len(texts))}/{len(texts)}", flush=True)
        parts.append(np.load(path))
    return np.vstack(parts)


def top(scores: np.ndarray, corpus: list[dict], k: int = TOP) -> list[str]:
    """PMIDs of the ``k`` best scores. The corpus is in PMID order, so ties go to the lower PMID."""
    return [corpus[i]["pmid"] for i in np.argsort(-scores, kind="stable")[:k]]


# --- Local systems -----------------------------------------------------------------


def words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower())


def bm25_scores(questions: list[str], texts: list[str]) -> np.ndarray:
    """Okapi BM25 with the settings fixed in the protocol."""
    counts = [Counter(words(t)) for t in texts]
    lengths = np.array([sum(c.values()) for c in counts], dtype=float)
    norm = BM25_K1 * (1 - BM25_B + BM25_B * lengths / lengths.mean())
    scores = np.zeros((len(questions), len(texts)))
    for qi, question in enumerate(questions):
        for term in words(question):
            tf = np.array([c[term] for c in counts], dtype=float)
            df = int((tf > 0).sum())
            idf = math.log(1 + (len(texts) - df + 0.5) / (df + 0.5))
            scores[qi] += idf * tf * (BM25_K1 + 1) / (tf + norm)
    return scores


def minilm_scores(questions: list[str], texts: list[str], windowed: bool) -> np.ndarray:
    """LitRAG v0.3.0's embedder, or the truncating one that v0.2.0 used."""
    from langchain_huggingface import HuggingFaceEmbeddings

    from index import DEFAULT_MODEL, get_embedder

    if windowed:
        embedder = get_embedder(DEFAULT_MODEL)
    else:
        embedder = HuggingFaceEmbeddings(
            model_name=DEFAULT_MODEL, encode_kwargs={"normalize_embeddings": True}
        )
    name = "minilm_windowed" if windowed else "minilm_truncated"
    docs = cached(name, texts, embedder.embed_documents, 200)
    return np.array([embedder.embed_query(q) for q in questions]) @ docs.T


def medcpt_scores(questions: list[str], texts: list[str]) -> np.ndarray:
    """MedCPT's query and article encoders, compared by inner product."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    def encoder(kind: str):
        tokenizer = AutoTokenizer.from_pretrained(MEDCPT.format(kind))
        model = AutoModel.from_pretrained(MEDCPT.format(kind)).eval()

        def embed(batch: list[str]) -> np.ndarray:
            with torch.no_grad():
                inputs = tokenizer(
                    batch, truncation=True, padding=True, max_length=512, return_tensors="pt"
                )
                return model(**inputs).last_hidden_state[:, 0].numpy()

        return embed

    docs = cached("medcpt", texts, encoder("Article"), 32)
    return encoder("Query")(questions) @ docs.T


# --- Voyage systems ------------------------------------------------------------------


def voyage(endpoint: str, body: dict) -> dict:
    """Call the Voyage API, waiting and retrying when it reports a rate limit."""
    key = os.environ.get("VOYAGE_API_KEY")
    if not key:
        raise SystemExit("Set VOYAGE_API_KEY in .env")
    url, headers = f"https://api.voyageai.com/v1/{endpoint}", {"Authorization": f"Bearer {key}"}
    for _ in range(30):
        try:
            resp = requests.post(url, json=body, headers=headers, timeout=120)
        except requests.RequestException as err:
            print(f"  Connection problem ({type(err).__name__}); waiting 21 s", flush=True)
            time.sleep(21)
            continue
        if resp.ok:
            return resp.json()
        if resp.status_code != 429 and resp.status_code < 500:
            raise SystemExit(f"Voyage error {resp.status_code}: {resp.text[:300]}")
        print("  Voyage is rate-limiting; waiting 21 s", flush=True)
        time.sleep(21)
    raise SystemExit("Voyage kept refusing requests. Run again later to resume.")


def voyage_scores(questions: list[str], texts: list[str]) -> np.ndarray:
    def embedder(input_type: str):
        def embed(batch: list[str]) -> list[list[float]]:
            body = {"model": VOYAGE_EMBED, "input": batch, "input_type": input_type, "truncation": False}
            data = voyage("embeddings", body)["data"]
            return [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]

        return embed

    docs = cached("voyage_docs", texts, embedder("document"), VOYAGE_BATCH)
    return cached("voyage_queries", questions, embedder("query"), len(questions)) @ docs.T


def rerank(question: str, pmids: list[str], by_pmid: dict[str, str]) -> list[str]:
    """Reorder ``pmids`` with the reranker, a few at a time to stay under the token limit.

    Each abstract is scored against the question on its own, so splitting is safe.
    """
    scored = []
    for i in range(0, len(pmids), VOYAGE_BATCH):
        group = pmids[i : i + VOYAGE_BATCH]
        body = {
            "model": VOYAGE_RERANK,
            "query": question,
            "documents": [by_pmid[p] for p in group],
            "truncation": False,
        }
        scored += [(-d["relevance_score"], int(group[d["index"]])) for d in voyage("rerank", body)["data"]]
    return [str(pmid) for _, pmid in sorted(scored)]


# --- Run -----------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--systems", nargs="+", choices=list("ABCDEF"), default=list("ABCD"))
    args = parser.parse_args()
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass

    questions, corpus = load()
    asked, texts = [q["question"] for q in questions], [c["text"] for c in corpus]
    by_pmid = {c["pmid"]: c["text"] for c in corpus}
    score = {
        "A": lambda: bm25_scores(asked, texts),
        "B": lambda: minilm_scores(asked, texts, windowed=False),
        "C": lambda: minilm_scores(asked, texts, windowed=True),
        "D": lambda: medcpt_scores(asked, texts),
        "E": lambda: voyage_scores(asked, texts),
    }
    OUT.mkdir(exist_ok=True)
    for system in args.systems:
        path = OUT / f"{system}.json"
        if system == "F":
            source = OUT / "E.json"
            if not source.exists():
                raise SystemExit("Run system E before F.")
            first = json.loads(source.read_text())
            ranked = json.loads(path.read_text()) if path.exists() else {}
            for q in questions:
                if q["id"] not in ranked:
                    ranked[q["id"]] = rerank(q["question"], first[q["id"]], by_pmid)
                    path.write_text(json.dumps(ranked, indent=1))
        else:
            rows = score[system]()
            ranked = {q["id"]: top(rows[i], corpus) for i, q in enumerate(questions)}
            path.write_text(json.dumps(ranked, indent=1))
        print(f"System {system}: ranked {len(ranked)} questions", flush=True)


if __name__ == "__main__":
    main()
