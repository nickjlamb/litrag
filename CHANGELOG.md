# Changelog

All notable changes to LitRAG are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-30

**Upgrading:** the first run after updating rebuilds your saved index once. Retrieval results may change, because long abstracts are now searched in full.

### Added

- **Faithfulness benchmark** (`benchmark/`): 61-claim hand-labelled set over the sample corpus (support level x quote status, incl. fabricated-quote cases) and a harness scoring LitRAG's two-stage judge against RAGAS and DeepEval faithfulness metrics with the same Claude judge model. Offline `--dry-run` validates the dataset without an API key; results land in `benchmark/results/`. First run: LitRAG 0.984 accuracy / 1.000 hallucination recall vs RAGAS 0.934 / 0.912 and DeepEval 0.803 / 0.647 — full error analysis in `benchmark/README.md`.

### Changed

- README leads with the faithfulness benchmark and explains how long abstracts are embedded.

### Fixed

- **Long abstracts are now embedded in full** (`index.py`): `all-MiniLM-L6-v2` drops everything past 256 tokens, so 14 of the 15 sample abstracts were indexed without their endings (53% of all tokens). Passages are now embedded in overlapping windows and averaged into one vector. The published faithfulness benchmark is unaffected, as it does not use retrieval.
- `get_or_build_index` rebuilds when the corpus, model or window setting changes. Previously it returned whatever index was already on disk, even for a different corpus.
- `faithfulness.grade_support` now runs on both anthropic SDK 0.x and 1.x (1.x removed the `temperature` kwarg from `messages.create`; it is now passed only where supported) — fixes fresh installs that resolve to SDK >= 1.0.

## [0.2.0] - 2026-08-28

### Added

- **Live corpus ingestion via the PubCrawl MCP server** (`ingest.py`): `load_from_pubcrawl` now talks to [PubCrawl](https://www.pharmatools.ai/pubcrawl) over stdio using the official `mcp` client (`search_pubmed` → `get_abstract`), with the previous direct NCBI E-utilities path kept as an explicit `via="eutils"` fallback. New `save_corpus` writes pulled abstracts in the documented corpus format, and the CLI gains `--via`, `--max-results`, and `--save`. Transient NCBI 429 rate-limit errors are retried with exponential backoff, and `NCBI_API_KEY` is forwarded to the spawned server for the higher request tier. Adds the `mcp` package as a dependency; the server itself installs with `npm install -g @pharmatools/pubcrawl`.

## [0.1.0] - 2026-08-23

First tagged release.

### Added

- **Ingestion** (`ingest.py`): markdown corpus parser (`## PMID:` / `**Title:**` / `**Source:**` blocks) and word-window chunking that carries `{pmid, title, source}` metadata through the whole pipeline.
- **Indexing** (`index.py`): local FAISS vector store over Hugging Face `sentence-transformers/all-MiniLM-L6-v2` embeddings, with build/save/load/get-or-build helpers — no managed vector-DB key required.
- **RAG chain** (`rag.py`): LangChain LCEL retrieval + generation chain returning a structured `{answer, claims:[{text, cited_quote, source}]}` — every claim must carry a verbatim quote from a retrieved passage.
- **Citation-faithfulness eval** (`faithfulness.py`): two-stage groundedness check — a deterministic quote locator (normalize + `rapidfuzz.partial_ratio`, 90-point threshold) that short-circuits fabricated quotes to `hallucinated_quote`, then an LLM-as-judge (forced tool use, prompt-cached passages) grading `supports` / `partial` / `contradicts` / `not_found`.
- **Demo** (`demo.py`): end-to-end run over three questions — two answerable from the corpus, one deliberately not — printing per-claim verdicts and an overall grounded flag.
- **Corpus** (`data/`): 15 real semaglutide abstracts (STEP, SELECT, SUSTAIN and related trials) so retrieval runs key-free out of the box.
- **Tests**: offline unit tests for the quote locator (exact hit, fuzzy hit, paraphrase rejection, fabricated quote, empty quote).
- **Examples** (`examples/`): four focused scripts — retrieval-only, ask-with-citations, catch-a-hallucination, bring-your-own-corpus.
- **Docs**: README with architecture diagram and quick start; from-the-build LangChain vs LlamaIndex framework notes (`docs/framework-notes.md`); contributing guide; issue and PR templates; `CITATION.cff`.
- **CI**: GitHub Actions workflow running `pytest` and `ruff check` on Python 3.10, 3.11, and 3.12.

[Unreleased]: https://github.com/nickjlamb/litrag/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/nickjlamb/litrag/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/nickjlamb/litrag/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/nickjlamb/litrag/releases/tag/v0.1.0
