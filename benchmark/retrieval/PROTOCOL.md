# Retrieval comparison: protocol

**Status:** frozen at git tag `retrieval-freeze`. No system had been run on these questions at that point. Any later change is logged at the end of this file with its date and reason.

## Question

Does better retrieval find an abstract that answers the question more often, and does that make LitRAG's citations more faithful?

## Corpus

3,193 PubMed abstracts, listed in `corpus_pmids.txt` (SHA-256 `0b5bf28bffe62a9fe91116ea8bc6c60defa000173a329eec36bf679246427b86`). They were found on 30 December 2026 with three searches, limited to English, human studies published from 2005 to November 2026, with retracted papers removed:

- randomised trials of GLP-1 receptor agonists, tirzepatide or orforglipron
- meta-analyses of GLP-1 receptor agonists or tirzepatide
- randomised trials with an SGLT2 inhibitor in the title

The SGLT2 trials are deliberate near misses: same patients, same outcomes, different drugs. Only PMIDs are published here, because the abstracts are under copyright. `build_corpus.py` downloads the text and checks it against the frozen version (SHA-256 of all PMIDs and abstracts: `fd592a03c5f08c8190660ee4a289a3ca5545cdba6224bc3fae4915bd42b62deb`).

## Questions

58 questions in `questions.csv` (SHA-256 `079a232839842f564cba0662d8c7e63e8d809500831802f8832a2e4e6109b2f0`): 50 that the corpus should answer and 8 that it should not.

Claude drafted 60 questions in everyday wording, without copying from abstracts. Nick Lamb, a medical writer, then reviewed every one: he reworded 42, kept 16 and dropped 2 unanswerable questions about missed doses and pen storage. His wording is closer to how a medical writer would ask, and also closer to the language of abstracts, which may help keyword search. The drafts and his decisions are in `questions_review.csv`.

The example papers show that a question is answerable. They are not the answer key.

The 27 benchmark claims used to choose the v0.3.0 embedding fix are not reused, because the fix was selected on them.

## Systems

| # | System | Runs |
|---|---|---|
| A | BM25 keyword search | locally |
| B | MiniLM, truncated at 256 tokens (LitRAG v0.2.0) | locally |
| C | MiniLM, full abstract in averaged windows (LitRAG v0.3.0) | locally |
| D | MedCPT, a biomedical search model | locally |
| E | voyage-4-large | Voyage API |
| F | voyage-4-large, top 20 reranked with rerank-3 | Voyage API |

Every system searches the same abstract text, without titles, as LitRAG does now. Nothing is tuned on these questions. If a model truncates its input, the share of text lost is reported.

Settings fixed in advance:

- **A:** Okapi BM25, k1 = 1.5, b = 0.75; lower-cased, split on anything that is not a letter or number, no stemming or stop words
- **B and C:** `sentence-transformers/all-MiniLM-L6-v2`; C uses LitRAG v0.3.0's 48-token window overlap
- **D:** `ncbi/MedCPT-Query-Encoder` and `ncbi/MedCPT-Article-Encoder`, 512-token limit, inner product
- **E:** Voyage API, `input_type` set to query or document, default dimensions
- **F:** the top 20 from E, reordered by rerank-3

Ties are broken by lower PMID. Exact model versions and package versions are recorded with the results.

## Relevance labels

The top 5 results from all six systems are pooled for each question, with duplicates removed and the order shuffled. The labeller sees the question and abstract, not which system found it or its rank.

| Label | Meaning |
|---|---|
| 2 | The abstract states an answer to the question |
| 1 | On topic, but does not answer it (for example, a protocol, or the wrong population or drug) |
| 0 | Not relevant |

An abstract that reports no effect still answers the question. At least 50 question and abstract pairs are labelled again, blind, a week later to check consistency.

If any abstract scores 2 for an "unanswerable" question, that question is dropped and the drop is reported. If no abstract scores 2 for an answerable question, it stays in and every system scores 0.

## Retrieval measures

- **Primary: success@4.** The share of the 50 answerable questions with at least one label-2 abstract in the top 4, which is what LitRAG passes to the model.
- **Secondary:** success@1, and mean reciprocal rank within the top 5.

Recall@10 is not reported. It would need every relevant abstract in the corpus to be labelled.

## Comparisons

1. C against B: did the v0.3.0 fix help? **(primary)**
2. E against C: does a paid model beat the free default?
3. E against D: does a general model beat a biomedical one?
4. F against E: does reranking add anything?

Differences are paired by question, with 95% bootstrap intervals (10,000 resamples). Comparisons 2 to 4 are secondary and are not corrected for multiple testing. All other comparisons are exploratory.

With 50 questions, only large differences can be detected. In simulation, a true gain of 20 points was detected about 60 to 85% of the time, depending on how often the systems disagree. A smaller or unclear difference will be reported as unresolved, not as equivalence.

## Effect on citations

Systems B and C, plus the system with the highest success@4 if it is neither, are run through LitRAG on all 58 questions with the same generation and judge models. Reported for each:

- share of claims judged faithful
- fabricated quotes
- answerable questions wrongly declined
- unanswerable questions correctly declined

This part is descriptive.

## Limits to state in the write-up

- One topic area, one labeller, and questions drafted by an AI model.
- Pooling only the top 5 can miss relevant abstracts that no system found.
- Voyage models are hosted, so results may not be exactly reproducible later.
- The author of LitRAG designed, labelled and ran the comparison.

## Changes after the freeze

**30 December 2026, after 33 of 962 labels. Clarification of the relevance labels; no results had been seen.** For questions that compare two treatments:

- **2:** the abstract gives a result comparing the two named treatments with each other, directly or indirectly, in words or numbers.
- **1:** it covers one or both treatments, but only against placebo or other drugs, or ranks them without saying how those two compare.
- **0:** it is about something else.

For every question, the answer must be stated in the abstract, not inferred or assumed to be in the full paper.

**1 January 2027, after labelling. Note on timestamps.** Nick Lamb read and judged every abstract. For the last 378 pairs he recorded his judgements away from the labelling page and entered them in bulk from 15:59 that day, so their timestamps show when they were entered, not how long each took.

**1 January 2027, after scoring. Change to the consistency check.** Of the 50 pairs labelled again, 25 are now drawn from the bulk-entered labels and 25 from the rest, so that the two can be compared.

**1 January 2027, before any answers were generated. Details of the citation test:**

- E and F tied on success@4, so E is the third system tested: it does the same job with one fewer step.
- Each system's top 4 abstracts go to LitRAG's own prompt, answer format and citation check. `claude-sonnet-4-6` writes and judges the answers, at temperature 0, once per question.
- The output limit is 4,096 tokens instead of LitRAG's 1,024, so that a long answer is not cut off and counted as a refusal.
- An answer counts as declined when it makes no claims, as LitRAG's prompt asks. Any claim at all counts as not declined.
- A faithful claim is one its source supports. It is not necessarily a claim that answers the question.
- The same model writes and judges the answers, which may make the judge lenient. This applies equally to all three systems.

**1 January 2027, after a trial on question q01 (3 of 174 answers). One measure added, exploratory.** In the trial, one answer was fully faithful but said the abstracts did not give the figure asked for. Faithfulness alone would miss this. So we also report **grounded answers**: the share of answerable questions where at least one faithful claim cites an abstract labelled 2. It uses the existing labels and no further model calls.
