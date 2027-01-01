"""Score the six systems against the labels, as set out in PROTOCOL.md.

    python benchmark/retrieval/score.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SYSTEMS = {
    "A": "BM25",
    "B": "MiniLM, truncated (v0.2.0)",
    "C": "MiniLM, full abstract (v0.3.0)",
    "D": "MedCPT",
    "E": "voyage-4-large",
    "F": "voyage-4-large + rerank-3",
}
COMPARISONS = [("C", "B"), ("E", "C"), ("E", "D"), ("F", "E")]  # the first is primary
RESAMPLES, SEED = 10_000, 0


def metrics(pmids: list[str], labels: dict[str, int]) -> dict[str, float]:
    """Success@1, success@4 and reciprocal rank for one question's top 5."""
    hits = [labels[p] == 2 for p in pmids[:5]]
    first = hits.index(True) + 1 if True in hits else None
    return {
        "success@4": float(any(hits[:4])),
        "success@1": float(hits[0]),
        "mrr@5": 1 / first if first else 0.0,
    }


def interval(values: np.ndarray) -> tuple[float, float]:
    """95% percentile bootstrap interval for a mean over questions."""
    rng = np.random.default_rng(SEED)
    means = values[rng.integers(0, len(values), (RESAMPLES, len(values)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    from run_systems import load

    questions, _ = load()
    pool = json.loads((HERE / "pool.json").read_text())
    labels: dict[str, dict[str, int]] = {}
    with (HERE / "labels.csv").open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            labels.setdefault(r["question_id"], {})[r["pmid"]] = int(r["label"])
    unlabelled = [(q, p) for q, p in pool if p not in labels.get(q, {})]
    if unlabelled:
        raise SystemExit(f"{len(unlabelled)} pairs have no label yet.")

    answerable = [q["id"] for q in questions if q["answerable"] == "yes"]
    dropped = [q["id"] for q in questions if q["answerable"] == "no" and 2 in labels[q["id"]].values()]
    no_answer = [q for q in answerable if 2 not in labels[q].values()]
    rankings = {s: json.loads((HERE / "rankings" / f"{s}.json").read_text()) for s in SYSTEMS}
    rows = {s: [metrics(rankings[s][q], labels[q]) for q in answerable] for s in SYSTEMS}
    values = {s: {m: np.array([r[m] for r in rows[s]]) for m in rows[s][0]} for s in SYSTEMS}

    result = {
        "n_answerable": len(answerable),
        "label_counts": dict(sorted(Counter(v for d in labels.values() for v in d.values()).items())),
        "unanswerable_dropped": dropped,
        "answerable_with_no_answer_found": no_answer,
        "systems": {
            s: {m: {"mean": float(v.mean()), "ci": interval(v)} for m, v in values[s].items()} for s in SYSTEMS
        },
        "comparisons": [],
    }
    for x, y in COMPARISONS:
        for m in values[x]:
            diff = values[x][m] - values[y][m]
            result["comparisons"].append(
                {
                    "compare": f"{x} - {y}",
                    "metric": m,
                    "difference": float(diff.mean()),
                    "ci": interval(diff),
                    "better": int((diff > 0).sum()),
                    "worse": int((diff < 0).sum()),
                }
            )
    (HERE / "results.json").write_text(json.dumps(result, indent=1))

    print(f"{len(answerable)} answerable questions. Labels: {result['label_counts']}")
    print(f"Unanswerable questions dropped: {dropped or 'none'}")
    print(f"Answerable questions where no system found an answer: {no_answer or 'none'}\n")
    for s, name in SYSTEMS.items():
        cells = [f"{m} {d['mean']:.2f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}]" for m, d in result["systems"][s].items()]
        print(f"{s}  {name:<32}" + "  ".join(cells))
    print()
    for c in result["comparisons"]:
        lo, hi = c["ci"]
        print(f"{c['compare']}  {c['metric']:<10}{c['difference']:+.2f} [{lo:+.2f}, {hi:+.2f}]  better {c['better']}, worse {c['worse']}")


if __name__ == "__main__":
    main()
