"""Build / load the FAISS index.

By default, embedding and retrieval run fully local — no managed vector-DB key. The first call
downloads the sentence-transformers model (~90 MB) from Hugging Face; after that it
runs offline.

MiniLM only reads the first 256 tokens of its input and silently drops the rest, which is
less than half of a typical structured abstract. ``WindowedEmbeddings`` embeds the whole
passage in overlapping windows and averages them, so results and conclusions are searchable.

Set LITRAG_EMBEDDING_MODEL=voyage-4-large to use Voyage's hosted model instead. It found more
answers in the provisional results in benchmark/retrieval/, but it needs VOYAGE_API_KEY and
sends your passages and questions to Voyage.
"""

from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_PATH = "faiss_index/"
WINDOW_OVERLAP = 48  # tokens shared by neighbouring windows


def window_spans(n_tokens: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Return (start, end) token ranges of at most ``size`` that cover ``n_tokens``."""
    if n_tokens <= size:
        return [(0, n_tokens)]
    spans, start = [], 0
    while start + size < n_tokens:
        spans.append((start, start + size))
        start += size - overlap
    spans.append((start, n_tokens))
    return spans


class WindowedEmbeddings(HuggingFaceEmbeddings):
    """Embed long passages in full instead of letting the model truncate them.

    Still one vector per passage: the normalized mean of its window vectors. Retrieval,
    generation and the judge therefore keep working on whole abstracts, unchanged.
    """

    def _windows(self, text: str) -> list[str]:
        tokenizer = self._client.tokenizer
        size = self._client.max_seq_length - tokenizer.num_special_tokens_to_add()
        offsets = tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
            verbose=False,
        )["offset_mapping"]
        if len(offsets) <= size:
            return [text]
        spans = window_spans(len(offsets), size, WINDOW_OVERLAP)
        return [text[offsets[a][0] : offsets[b - 1][1]] for a, b in spans]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        windows = [self._windows(t) for t in texts]
        flat = iter(super().embed_documents([w for ws in windows for w in ws]))
        vectors = []
        for ws in windows:
            mean = np.mean([next(flat) for _ in ws], axis=0)
            vectors.append((mean / np.linalg.norm(mean)).tolist())
        return vectors


class VoyageEmbeddings(Embeddings):
    """Voyage AI's hosted embedding models (optional; needs VOYAGE_API_KEY)."""

    url = "https://api.voyageai.com/v1/embeddings"
    batch = 8  # keeps requests under the token limit of an account with no card
    attempts, wait = 10, 21  # without a card, Voyage allows 3 requests a minute

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        import requests

        key = os.environ.get("VOYAGE_API_KEY")
        if not key:
            raise RuntimeError(f"Set VOYAGE_API_KEY to use {self.model_name}")
        body = {"model": self.model_name, "input": texts, "input_type": input_type, "truncation": False}
        for attempt in range(self.attempts):
            resp = requests.post(self.url, json=body, headers={"Authorization": f"Bearer {key}"}, timeout=120)
            if resp.status_code != 429 or attempt == self.attempts - 1:
                break
            time.sleep(self.wait)
        if not resp.ok:
            raise RuntimeError(f"Voyage error {resp.status_code}: {resp.text[:300]}")
        return [d["embedding"] for d in sorted(resp.json()["data"], key=lambda d: d["index"])]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        batches = (texts[i : i + self.batch] for i in range(0, len(texts), self.batch))
        return [vector for batch in batches for vector in self._embed(batch, "document")]

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]


def get_embedder(model: str | None = None) -> Embeddings:
    """Return the embedder for ``model``, LITRAG_EMBEDDING_MODEL or the local default.

    Every option reads each passage in full and returns normalized embeddings, so FAISS
    ranks by cosine similarity.
    """
    model = model or os.environ.get("LITRAG_EMBEDDING_MODEL") or DEFAULT_MODEL
    if model.startswith("voyage-"):
        return VoyageEmbeddings(model)
    return WindowedEmbeddings(
        model_name=model,
        encode_kwargs={"normalize_embeddings": True},
    )


def build_index(docs: list[Document], embedder: Embeddings | None = None) -> FAISS:
    """Embed ``docs`` and build an in-memory FAISS vector store."""
    embedder = embedder or get_embedder()
    return FAISS.from_documents(docs, embedder)


def save_index(store: FAISS, path: str = INDEX_PATH) -> None:
    """Persist a FAISS index to disk."""
    store.save_local(path)


def load_index(path: str = INDEX_PATH, embedder: Embeddings | None = None) -> FAISS:
    """Load a persisted FAISS index from disk.

    ``allow_dangerous_deserialization`` is required because FAISS stores the docstore
    as a pickle; it is safe here since we only ever load an index this repo wrote.
    """
    embedder = embedder or get_embedder()
    return FAISS.load_local(path, embedder, allow_dangerous_deserialization=True)


def _fingerprint(docs: list[Document], embedder: Embeddings) -> str:
    """Hash everything the index depends on: the passages, the model and the windowing."""
    parts = [type(embedder).__name__, embedder.model_name, WINDOW_OVERLAP]
    parts += [[d.page_content, d.metadata] for d in docs]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def get_or_build_index(
    docs: list[Document],
    path: str = INDEX_PATH,
    embedder: Embeddings | None = None,
    rebuild: bool = False,
) -> FAISS:
    """Load the index from ``path`` if it matches ``docs``, otherwise build and save it.

    The common entry point for the demo: embed once, reuse thereafter. A changed corpus,
    model or window setting triggers a rebuild, so a stale index is never served.
    """
    embedder = embedder or get_embedder()
    fingerprint = _fingerprint(docs, embedder)
    fingerprint_file = os.path.join(path, "fingerprint.txt")
    if not rebuild and os.path.isfile(fingerprint_file):
        with open(fingerprint_file, encoding="utf-8") as fh:
            if fh.read() == fingerprint:
                return load_index(path, embedder)
    store = build_index(docs, embedder)
    save_index(store, path)
    with open(fingerprint_file, "w", encoding="utf-8") as fh:
        fh.write(fingerprint)
    return store


if __name__ == "__main__":
    from ingest import load_documents

    docs = load_documents()
    embedder = get_embedder()
    print(f"Embedding {len(docs)} passages with {embedder.model_name} ...")
    store = get_or_build_index(docs, embedder=embedder, rebuild=True)
    print(f"Built FAISS index, saved to {INDEX_PATH}")

    hits = store.similarity_search("Does semaglutide reduce cardiovascular events?", k=3)
    print("\nTop hits for a sample query:")
    for d in hits:
        print(f"  [{d.metadata['pmid']}] {d.metadata['title'][:70]}")
