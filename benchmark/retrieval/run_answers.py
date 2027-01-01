"""Answer every question from each system's top 4, then check the citations.

Uses LitRAG's own prompt, answer format, models and citation check. Each answer is saved as
it finishes, so a stopped run can resume. Needs ANTHROPIC_API_KEY in .env.

The saved answers came from LitRAG v0.3.0. Later versions use a different model, prompt and
citation check, so check out the tag `retrieval-answers` to make new ones. --summary works anywhere.

    python benchmark/retrieval/run_answers.py --limit 1    # trial: one question per system
    python benchmark/retrieval/run_answers.py              # the rest
    python benchmark/retrieval/run_answers.py --summary    # results so far, no API calls
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(HERE), str(ROOT)]

OUT = HERE / "answers"
SYSTEMS = ["B", "C", "E"]
TOP_K = 4
MAX_TOKENS = 4096  # LitRAG's 1,024 could cut off a long answer and look like a refusal
PRICES = {"input": 3.0, "write": 3.75, "read": 0.3, "output": 15.0}  # USD per million, Sonnet 4.6


class Budget:
    """Add up the cost of every API call and stop new ones at the limit."""

    def __init__(self, limit: float) -> None:
        self.limit, self.spent, self.lock = limit, 0.0, threading.Lock()

    def install(self) -> None:
        from anthropic.resources.messages import Messages

        original = Messages.create

        @functools.wraps(original)
        def create(*args, **kwargs):
            if self.spent >= self.limit:
                raise BudgetReached
            response = original(*args, **kwargs)
            u = response.usage
            cost = (
                u.input_tokens * PRICES["input"]
                + (u.cache_creation_input_tokens or 0) * PRICES["write"]
                + (u.cache_read_input_tokens or 0) * PRICES["read"]
                + u.output_tokens * PRICES["output"]
            ) / 1e6
            with self.lock:
                self.spent += cost
            return response

        Messages.create = create


class BudgetReached(Exception):
    pass


def generate(question: str, docs: list) -> dict:
    """Run LitRAG's generation step on a fixed set of passages."""
    import rag
    from langchain_anthropic import ChatAnthropic

    llm = ChatAnthropic(model=rag.GEN_MODEL, temperature=0, max_tokens=MAX_TOKENS, max_retries=5)
    chain = rag.PROMPT | llm.with_structured_output(rag.StructuredAnswer, include_raw=True)
    out = chain.invoke({"context": rag.format_context(docs), "question": question})
    if out["raw"].response_metadata.get("stop_reason") == "max_tokens":
        raise ValueError("answer was cut off")
    if out["parsing_error"] or out["parsed"] is None:
        raise ValueError(f"answer could not be read: {out['parsing_error']}")
    return {
        "answer": out["parsed"].answer,
        "claims": [c.model_dump() for c in out["parsed"].claims],
        "retrieved": docs,
    }


def run_one(system: str, question: dict, pmids: list[str], corpus: dict[str, dict]) -> None:
    """Answer and check one question, and save the result."""
    import faithfulness
    from langchain_core.documents import Document

    docs = [
        Document(page_content=corpus[p]["text"], metadata={"pmid": p, "title": corpus[p]["title"]}) for p in pmids
    ]
    result = generate(question["question"], docs)
    grade = faithfulness.grade_answer(result)
    record = {
        "system": system,
        "question_id": question["id"],
        "pmids": pmids,
        "answer": result["answer"],
        "verdicts": grade["verdicts"],
    }
    path = OUT / f"{system}_{question['id']}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def summarise(questions: list[dict]) -> None:
    """Print and save the measures listed in the protocol."""
    answerable = {q["id"] for q in questions if q["answerable"] == "yes"}
    with (HERE / "labels.csv").open(newline="", encoding="utf-8") as fh:
        answers_it = {(r["question_id"], r["pmid"]) for r in csv.DictReader(fh) if r["label"] == "2"}
    summary = {}
    for system in SYSTEMS:
        records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob(f"{system}_*.json"))]
        verdicts = [v for r in records for v in r["verdicts"]]
        yes = [r for r in records if r["question_id"] in answerable]
        no = [r for r in records if r["question_id"] not in answerable]
        summary[system] = {
            "questions": len(records),
            "claims": len(verdicts),
            "faithful_claims": sum(v["faithful"] for v in verdicts),
            "fabricated_quotes": sum(v["label"] == "hallucinated_quote" for v in verdicts),
            "labels": dict(Counter(v["label"] for v in verdicts)),
            "answers_with_an_unfaithful_claim": sum(any(not v["faithful"] for v in r["verdicts"]) for r in records),
            "answerable": len(yes),
            "grounded_answers": sum(
                any(v["faithful"] and (r["question_id"], str(v["source"])) in answers_it for v in r["verdicts"])
                for r in yes
            ),
            "answerable_declined": sorted(r["question_id"] for r in yes if not r["verdicts"]),
            "unanswerable": len(no),
            "unanswerable_declined": sorted(r["question_id"] for r in no if not r["verdicts"]),
        }
        s = summary[system]
        share = f"{s['faithful_claims'] / s['claims']:.1%}" if s["claims"] else "n/a"
        print(
            f"{system}: {s['questions']} questions, {s['claims']} claims, {share} faithful, "
            f"{s['fabricated_quotes']} fabricated quotes | grounded answers "
            f"{s['grounded_answers']}/{s['answerable']} | answerable declined "
            f"{len(s['answerable_declined'])}/{s['answerable']} | unanswerable declined "
            f"{len(s['unanswerable_declined'])}/{s['unanswerable']}"
        )
    (HERE / "results_answers.json").write_text(json.dumps(summary, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--max-usd", type=float, default=15.0, help="stop once this run has spent this much")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()

    from dotenv import load_dotenv

    from run_systems import load

    load_dotenv(ROOT / ".env")
    questions, records = load()
    corpus = {c["pmid"]: c for c in records}
    OUT.mkdir(exist_ok=True)
    if args.summary:
        return summarise(questions)

    import rag

    if rag.GEN_MODEL != "claude-sonnet-4-6":
        raise SystemExit("This LitRAG version differs from the one tested. Check out the tag retrieval-answers.")

    rankings = {s: json.loads((HERE / "rankings" / f"{s}.json").read_text()) for s in SYSTEMS}
    jobs = [
        (s, q, rankings[s][q["id"]][:TOP_K], corpus)
        for q in questions[: args.limit]
        for s in SYSTEMS
        if not (OUT / f"{s}_{q['id']}.json").exists()
    ]
    budget = Budget(args.max_usd)
    budget.install()
    failed = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run_one, *job): f"{job[0]} {job[1]['id']}" for job in jobs}
        for n, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
                print(f"{n}/{len(jobs)}  {futures[future]} done  (${budget.spent:.2f} so far)", flush=True)
            except Exception as err:  # keep going; anything that failed is retried on the next run
                failed.append(futures[future])
                print(f"{n}/{len(jobs)}  {futures[future]} FAILED: {type(err).__name__}: {err}", flush=True)
    if failed:
        print(f"\n{len(failed)} not finished. Run the same command again to retry them.")
    print(f"\nThis run cost about ${budget.spent:.2f}.\n")
    summarise(questions)


if __name__ == "__main__":
    main()
