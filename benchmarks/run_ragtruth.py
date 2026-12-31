"""Evaluate Dokis on the RAGTruth TRAIN split (QA + Summary). Never reads test rows.

usage: python benchmarks/run_ragtruth.py <RAGTruth/dataset dir> [out.json]
"""
import json, logging, re, sys, zlib
from collections import defaultdict
from pathlib import Path
import numpy as np
logging.disable(logging.CRITICAL)
import dokis
from dokis import Config, Chunk, ProvenanceMiddleware

data = Path(sys.argv[1])
src = {}
for l in open(data / "source_info.jsonl"):
    d = json.loads(l)
    if d["task_type"] in ("QA", "Summary"): src[d["source_id"]] = d
rows = []
for l in open(data / "response.jsonl"):
    d = json.loads(l)
    if d["split"] == "train" and d["quality"] == "good" and d["source_id"] in src: rows.append(d)

def windows(text, n):
    out, cur, k = [], [], 0
    for s in re.split(r"(?<=[.!?])\s+", text):
        cur.append(s); k += len(s.split())
        if k >= n: out.append(" ".join(cur)); cur, k = [], 0
    if cur: out.append(" ".join(cur))
    return out

def chunks(d, n=100):
    if d["task_type"] == "QA":
        t = [p for p in re.split(r"(?=passage \d+:)", d["source_info"]["passages"]) if p.strip()]
    else:
        t = windows(d["source_info"], n)
    return [Chunk(content=c.strip(), source_url=f"https://src.example/{i}") for i, c in enumerate(t)]

mw = ProvenanceMiddleware(Config(claim_threshold=0.0))  # contradiction checks stay on
recs, errs = [], 0
for r in rows:
    d = src[r["source_id"]]
    try: res = mw.audit("", chunks(d), r["response"])
    except Exception as e: errs += 1; print("ERR", type(e).__name__, str(e)[:100]); continue
    recs.append(dict(id=r["id"], sid=r["source_id"], task=d["task_type"], model=r["model"], y=bool(r["labels"]),
        words=len(r["response"].split()), half=zlib.crc32(r["source_id"].encode()) % 2,
        claims=[(c.text, c.supported, c.confidence) for c in res.claims],
        labels=[x["text"] for x in r["labels"]], response=r["response"]))
if len(sys.argv) > 2: json.dump(recs, open(sys.argv[2], "w"))

def rate(r, t):
    c = r["claims"]
    return sum(s and k >= t for _, s, k in c) / len(c) if c else 0.0
def met(rs, t, m):
    f = np.array([rate(r, t) < m or not r["claims"] for r in rs]); y = np.array([r["y"] for r in rs])
    tp, fp = (f & y).sum(), (f & ~y).sum()
    rec, fpr = tp / y.sum(), fp / (~y).sum(); pr = tp / max(f.sum(), 1)
    return rec, fpr, pr, 2 * pr * rec / max(pr + rec, 1e-9), rec - fpr
def auc(rs, score):
    s = np.array([score(r) for r in rs]); y = np.array([r["y"] for r in rs])
    a, b = s[y], np.sort(s[~y])
    return ((np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")) / 2).mean() / len(b)

print("dokis", dokis.__file__, "| responses", len(recs), "errors", errs)
for task in ("QA", "Summary", "ALL"):
    rs = [r for r in recs if task in (r["task"], "ALL")]
    print(f"\n### {task}: n={len(rs)} hallucinated={np.mean([r['y'] for r in rs]):.3f} mean claims={np.mean([len(r['claims']) for r in rs]):.1f} zero-claim={sum(not r['claims'] for r in rs)}")
    print("default .35/.80  caught %.3f  false alarm %.3f  prec %.3f  f1 %.3f  J %.3f" % met(rs, .35, .8))
    print("AUROC: 1-rate@.35 %.3f | 1-mean conf %.3f | 1-min conf %.3f | length only %.3f" % (
        auc(rs, lambda r: 1 - rate(r, .35)), auc(rs, lambda r: 1 - np.mean([k for *_, k in r["claims"]] or [0])),
        auc(rs, lambda r: 1 - min([k for *_, k in r["claims"]] or [0])), auc(rs, lambda r: r["words"])))
    A = [r for r in rs if r["half"] == 0]; B = [r for r in rs if r["half"] == 1]
    grid = [(met(A, t, m)[4], t, m) for t in np.arange(.2, .96, .05) for m in np.arange(.3, 1.01, .05)]
    j, t, m = max(grid)
    print(f"tuned on half A: threshold={t:.2f} min_rate={m:.2f}; on half B: caught %.3f  false alarm %.3f  prec %.3f  f1 %.3f  J %.3f" % met(B, t, m))
    for t in (.35, .5, .6, .7, .8):
        print(f"  t={t:.2f} ", "  ".join("min%.1f: %.2f/%.2f" % (m, *met(rs, t, m)[:2]) for m in (.5, .6, .7, .8, .9, 1.0)))
B = [r for r in recs if r["half"] == 1]
print("\nCandidate defaults on half B (caught / false alarm):")
for t, m in ((.35, .8), (.35, .7), (.3, .8), (.25, .8), (.2, .8), (.2, .7), (.15, .8), (.1, .8)):
    print(f"  t={t:.2f} min={m:.1f} ", "  ".join("%s %.2f/%.2f" % (k, *met([r for r in B if k in (r["task"], "ALL")], t, m)[:2]) for k in ("QA", "Summary", "ALL")))
