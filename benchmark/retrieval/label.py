"""Label the pooled search results, blind, in a local web page.

Pools the top 5 results of all six systems for each question, removes duplicates and
shuffles them. The page never shows which system found an abstract. Each label is saved
to disk as it is made, so you can stop and carry on at any time.

    python benchmark/retrieval/label.py             # label the pool
    python benchmark/retrieval/label.py --retest    # relabel 50 pairs, a week or more later
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import webbrowser
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DEPTH, SEED, RETEST_SIZE, RETEST_DAYS = 5, 20261230, 50, 7
BULK_FROM = "2027-01-01T15:59:10"  # later labels were entered in bulk; see PROTOCOL.md
FIELDS = ["question_id", "pmid", "label", "labelled_at"]
SECTION = re.compile(r"(?<=[.;)\]?!%] )(?=[A-Z][A-Z /,&'-]{3,60}: )")


def build_pool(questions: list[dict]) -> list[list[str]]:
    """Return shuffled [question id, PMID] pairs, grouped by question."""
    path = HERE / "pool.json"
    if path.exists():
        return json.loads(path.read_text())
    missing = [s for s in "ABCDEF" if not (HERE / "rankings" / f"{s}.json").exists()]
    if missing:
        raise SystemExit(f"Not ready: no results yet for system {', '.join(missing)}.")
    rankings = [json.loads((HERE / "rankings" / f"{s}.json").read_text()) for s in "ABCDEF"]
    unfinished = [s for s, r in zip("ABCDEF", rankings) if len(r) != len(questions)]
    if unfinished:
        raise SystemExit(f"Not ready: system {', '.join(unfinished)} has not finished.")
    rng = random.Random(SEED)
    order = [q["id"] for q in questions]
    rng.shuffle(order)
    pool = []
    for qid in order:
        pmids = sorted({p for r in rankings for p in r[qid][:DEPTH]})
        rng.shuffle(pmids)
        pool += [[qid, p] for p in pmids]
    path.write_text(json.dumps(pool))
    return pool


def read_labels(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as fh:
        return {(r["question_id"], r["pmid"]): r for r in csv.DictReader(fh)}


def write_labels(path: Path, labels: dict[tuple[str, str], dict]) -> None:
    """Rewrite the file in one step, so a crash cannot leave it half-written."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, FIELDS)
        writer.writeheader()
        writer.writerows(labels.values())
    os.replace(tmp, path)


def retest_pairs(pool: list[list[str]]) -> list[list[str]]:
    """Choose the pairs to label again, once every pair is labelled and a week has passed."""
    first = read_labels(HERE / "labels.csv")
    if len(first) < len(pool):
        raise SystemExit("Finish the first round before the retest.")
    last = max(datetime.fromisoformat(r["labelled_at"]) for r in first.values())
    if datetime.now() < last + timedelta(days=RETEST_DAYS):
        raise SystemExit(f"Too soon: the retest opens on {last + timedelta(days=RETEST_DAYS):%d %B %Y}.")
    rng = random.Random(SEED + 1)
    bulk = [p for p in pool if first[tuple(p)]["labelled_at"] >= BULK_FROM]
    rest = [p for p in pool if first[tuple(p)]["labelled_at"] < BULK_FROM]
    pairs = rng.sample(bulk, RETEST_SIZE // 2) + rng.sample(rest, RETEST_SIZE // 2)
    rng.shuffle(pairs)
    return pairs


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>LitRAG labelling</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d2326;--soft:#5b666b;--line:#d9dedf;--go:#0d6b70}
@media(prefers-color-scheme:dark){:root{--bg:#15191b;--card:#1e2427;--ink:#e8ecec;--soft:#a3aeb2;--line:#39434a;--go:#5cc3c8}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.6 -apple-system,Segoe UI,sans-serif}
header{position:sticky;top:0;background:var(--card);border-bottom:1px solid var(--line);padding:14px 24px}
.in{max-width:820px;margin:0 auto}h1{font-size:21px;line-height:1.35;margin:4px 0 0}
.meta{display:flex;justify-content:space-between;gap:16px;color:var(--soft);font-size:14px}
main{max-width:820px;margin:0 auto;padding:22px 24px 150px}h2{font-size:17px;line-height:1.4;margin:0 0 12px}
p{margin:0 0 12px}footer{position:fixed;bottom:0;left:0;right:0;background:var(--card);border-top:1px solid var(--line);padding:12px 24px}
.row{display:flex;gap:10px}button{flex:1;font:inherit;font-size:15px;padding:10px 8px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--ink);cursor:pointer}
button.on{border-color:var(--go);box-shadow:inset 0 0 0 1px var(--go);font-weight:600}button.nav{flex:0 0 84px}
button:focus-visible{outline:2px solid var(--go);outline-offset:2px}kbd{font:600 13px ui-monospace,monospace;color:var(--go)}
#err{color:#b3261e;font-size:14px}</style></head><body>
<header><div class="in"><div class="meta"><span id="where"></span><span id="done"></span></div><h1 id="q"></h1></div></header>
<main><h2 id="t"></h2><div id="a"></div></main>
<footer><div class="in"><div id="err" role="alert"></div><div class="row">
<button class="nav" id="back">&larr; Back</button>
<button data-l="2"><kbd>2</kbd> Answers it</button><button data-l="1"><kbd>1</kbd> On topic, no answer</button>
<button data-l="0"><kbd>0</kbd> Not relevant</button><button class="nav" id="next">Next &rarr;</button></div></div></footer>
<script>
let D,i=0,busy=false;const $=x=>document.getElementById(x);
function show(){const d=D[i],n=D.filter(x=>x.label!==null).length;$('q').textContent=d.question;$('t').textContent=d.title;
$('a').replaceChildren(...d.sections.map(s=>{const p=document.createElement('p');p.textContent=s;return p}));
const g=D.filter(x=>x.qid===d.qid);$('where').textContent=RETEST?'Retest':`Abstract ${g.indexOf(d)+1} of ${g.length} for this question`;
$('done').textContent=`${n} of ${D.length} labelled`+(n===D.length?' \\u2013 all done':'');
document.querySelectorAll('[data-l]').forEach(b=>b.classList.toggle('on',d.label===b.dataset.l));scrollTo(0,0)}
function move(k){i=Math.max(0,Math.min(D.length-1,i+k));$('err').textContent='';show()}
async function label(l){if(busy)return;busy=true;const d=D[i];try{const r=await fetch('/label',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({i,label:l})});
if(!r.ok)throw 0;d.label=l;$('err').textContent='';if(i<D.length-1)i++;show()}catch{$('err').textContent='Not saved. Check that the Terminal window is still running, then try again.'}busy=false}
document.querySelectorAll('[data-l]').forEach(b=>b.onclick=()=>{b.blur();label(b.dataset.l)});$('back').onclick=()=>move(-1);$('next').onclick=()=>move(1);
addEventListener('keydown',e=>{if(e.metaKey||e.ctrlKey||e.altKey||e.repeat)return;if('012'.includes(e.key)&&e.key.length===1)label(e.key);else if(e.key==='ArrowLeft')move(-1);else if(e.key==='ArrowRight')move(1)});
const RETEST=__RETEST__;fetch('/data').then(r=>r.json()).then(x=>{D=x;const k=D.findIndex(d=>d.label===null);i=k<0?D.length-1:k;show()});
</script></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--retest", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    from run_systems import load

    questions, corpus = load()
    asked, docs = {q["id"]: q["question"] for q in questions}, {c["pmid"]: c for c in corpus}
    pairs = build_pool(questions)
    if args.retest:
        pairs = retest_pairs(pairs)
    path = HERE / ("labels_retest.csv" if args.retest else "labels.csv")
    labels = read_labels(path)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body: str, kind: str = "application/json", code: int = 200) -> None:
            data = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/":
                self.reply(PAGE.replace("__RETEST__", json.dumps(args.retest)), "text/html")
            elif self.path == "/data":
                rows = [
                    {
                        "qid": q,
                        "question": asked[q],
                        "title": docs[p]["title"],
                        "sections": SECTION.split(docs[p]["text"]),
                        "label": labels[q, p]["label"] if (q, p) in labels else None,
                    }
                    for q, p in pairs
                ]
                self.reply(json.dumps(rows))
            else:
                self.reply("{}", code=404)

        def do_POST(self) -> None:
            # Requiring JSON stops other web pages from posting labels here.
            if self.path != "/label" or self.headers.get("Content-Type") != "application/json":
                return self.reply("{}", code=400)
            sent = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if sent.get("label") not in ("0", "1", "2") or not 0 <= sent.get("i", -1) < len(pairs):
                return self.reply("{}", code=400)
            q, p = pairs[sent["i"]]
            now = datetime.now().isoformat(timespec="seconds")
            labels[q, p] = dict(zip(FIELDS, (q, p, sent["label"], now)))
            write_labels(path, labels)
            self.reply("{}")

        def log_message(self, *_args) -> None:
            pass

    url = f"http://localhost:{args.port}"
    print(f"{len(labels)} of {len(pairs)} labelled. Labelling page: {url}\nPress Ctrl+C here to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
    except KeyboardInterrupt:
        print(f"\nStopped. {len(labels)} of {len(pairs)} labels saved in {path.name}.")


if __name__ == "__main__":
    main()
