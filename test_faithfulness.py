"""Unit tests for the deterministic quote locator.

These run without an API key — they only exercise the Stage-1 quote check
(``locate_quote`` / ``locate``), which is what catches fabricated citations for free.

    pytest test_faithfulness.py
"""

import faithfulness
from faithfulness import locate, locate_quote

SOURCE = (
    "A primary cardiovascular end-point event occurred in 569 of the 8803 patients "
    "(6.5%) in the semaglutide group and in 701 of the 8801 patients (8.0%) in the "
    "placebo group (hazard ratio, 0.80; 95% confidence interval, 0.72 to 0.90; P<0.001)."
)


def test_exact_quote_is_found():
    assert locate_quote("hazard ratio, 0.80; 95% confidence interval, 0.72 to 0.90", SOURCE)


def test_fuzzy_quote_is_found():
    # Minor whitespace / casing differences should still match above threshold.
    assert locate_quote("Hazard Ratio, 0.80;  95% confidence  interval, 0.72 to 0.90", SOURCE)


def test_fabricated_quote_is_not_found():
    assert not locate_quote("semaglutide increased all-cause mortality by 35%", SOURCE)


def test_paraphrase_below_threshold_is_rejected():
    # A reworded "quote" is not verbatim — it must not pass as a located citation.
    paraphrase = "the drug cut heart attacks and strokes by about a fifth versus placebo"
    assert not locate_quote(paraphrase, SOURCE)


def test_empty_quote_is_not_found():
    assert not locate_quote("", SOURCE)


def test_locate_reports_score():
    hit = locate("6.5%) in the semaglutide group", SOURCE)
    assert hit["found"] and hit["score"] == 100.0

    miss = locate("a completely unrelated sentence about kidney transplants", SOURCE)
    assert not miss["found"] and miss["score"] < 90.0


def test_quote_joined_with_an_ellipsis_is_found():
    for dots in ("...", "…", " [...] ", ". . ."):
        quote = f"A primary cardiovascular end-point event occurred{dots}in the semaglutide group"
        assert locate(quote, SOURCE)["found"], dots


def test_ellipsis_quote_with_an_invented_part_is_rejected():
    assert not locate_quote("A primary cardiovascular end-point event occurred ... and cured everyone", SOURCE)
    # A few real words cannot vouch for a longer invented stretch.
    assert not locate_quote("hazard ratio, 0.80 ... semaglutide raised all-cause mortality by a third", SOURCE)


def test_ellipsis_quote_out_of_order_is_rejected():
    assert not locate_quote("hazard ratio, 0.80 ... A primary cardiovascular end-point event", SOURCE)


def test_bare_ellipsis_is_not_a_quote():
    assert not locate_quote("...", SOURCE)


class FakeDoc:
    def __init__(self, pmid, title, text):
        self.metadata, self.page_content = {"pmid": pmid, "title": title}, text


def test_judge_is_given_the_title_of_the_cited_source(monkeypatch):
    seen = {}

    def fake_judge(claim, passage, title=""):
        seen.update(title=title, passage=passage)
        return {"support": "supports", "rationale": "", "confidence": 1.0}

    monkeypatch.setattr(faithfulness, "grade_support", fake_judge)
    docs = [FakeDoc("1", "The SELECT Trial", SOURCE), FakeDoc("2", "Another Trial", "Other text.")]
    claim = {"text": "SELECT met its end point.", "cited_quote": "hazard ratio, 0.80", "source": "1"}
    assert faithfulness.grade_claim(claim, docs)["faithful"]
    assert seen == {"title": "The SELECT Trial", "passage": SOURCE}


def test_a_quote_found_only_in_the_title_is_not_located():
    docs = [FakeDoc("1", "The SELECT Trial", SOURCE)]
    claim = {"text": "x", "cited_quote": "The SELECT Trial", "source": "1"}
    assert faithfulness.grade_claim(claim, docs)["label"] == "hallucinated_quote"
