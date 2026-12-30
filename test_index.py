"""Tests for indexing. Skipped where the embedding stack isn't installed (e.g. CI).

The embedding tests download the ~90 MB MiniLM model on first run.
"""

import pytest

pytest.importorskip("langchain_huggingface")
pytest.importorskip("faiss")

import numpy as np
from langchain_core.documents import Document

from index import get_embedder, get_or_build_index, window_spans
from ingest import load_documents


@pytest.fixture(scope="module")
def embedder():
    return get_embedder()


@pytest.mark.parametrize("n", [1, 254, 255, 460, 461, 700])
def test_windows_cover_every_token_within_the_limit(n):
    spans = window_spans(n, size=254, overlap=48)
    assert {i for a, b in spans for i in range(a, b)} == set(range(n))
    assert all(0 < b - a <= 254 for a, b in spans)


def test_no_window_is_truncated_by_the_model(embedder):
    tokenizer, limit = embedder._client.tokenizer, embedder._client.max_seq_length
    for doc in load_documents():
        for window in embedder._windows(doc.page_content):
            assert len(tokenizer(window, truncation=False)["input_ids"]) <= limit


def test_text_past_the_model_limit_changes_the_embedding(embedder):
    text = next(d.page_content for d in load_documents() if d.metadata["pmid"] == "27633186")
    full, start_only = embedder.embed_documents([text, text[:1000]])
    assert np.dot(full, start_only) < 0.99


def test_short_text_is_embedded_as_before(embedder):
    text = "Semaglutide reduced cardiovascular events."
    assert np.allclose(embedder.embed_documents([text])[0], embedder.embed_query(text), atol=1e-5)


def test_changed_corpus_rebuilds_the_index(embedder, tmp_path):
    path = str(tmp_path / "index")
    first = [Document(page_content="heart", metadata={"pmid": "1"})]
    second = first + [Document(page_content="kidney", metadata={"pmid": "2"})]
    assert get_or_build_index(first, path, embedder).index.ntotal == 1
    assert get_or_build_index(second, path, embedder).index.ntotal == 2
