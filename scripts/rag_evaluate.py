"""Run labelled retrieval evaluation and optional answer checks; no private text in reports."""
import argparse
import html
import json
import re
import statistics
import time
import httpx
from pathlib import Path
from app.rag import KnowledgeBase, ROOT

CITATION = re.compile(r"\[((?:RB-\d+|DOC-[0-9a-f]{16}-\d+))\]")

def rank_metrics(relevant, retrieved, k):
    wanted = set(relevant)
    found = retrieved[:k]
    hits = len(wanted.intersection(found))
    first = next((i for i, item in enumerate(found, 1) if item in wanted), None)
    return dict(hit=float(hits > 0), recall=hits/len(wanted),
                precision=hits/k, reciprocal_rank=1/first if first else 0.0)

def evaluate(kb, cases, k=3, answers=False, progress=False):
    if k < 1 or not cases:
        raise ValueError("positive k and non-empty cases required")
    rows = []
    for index, case in enumerate(cases, 1):
        if progress:
            print(f"[{index}/{len(cases)}] {case['id']}", flush=True)
        start = time.perf_counter()
        relevant = case["relevant"]
        row = dict(id=case["id"], expected=relevant, retrieved=[], status="ok")
        sources = None
        stage = "retrieval"
        try:
            sources = kb.retrieve(case["question"], k)
            ids = [s["id"] for s in sources]
            row["retrieved"] = ids
            if relevant:
                row.update(rank_metrics(relevant, ids, k))
            else:
                row["abstained"] = not ids
            if answers:
                stage = "generation"
                result = kb.answer_from_sources(case["question"], sources)
                cited = set(CITATION.findall(result["answer"]))
                row["citations_valid"] = bool(cited) and cited.issubset(ids) if ids else not cited
                row["human_approval"] = result.get("human_approval_required") is True
                row["answer_type"] = result.get("answer_type", "abstention" if not ids else "unknown")
        except httpx.HTTPError as exc:
            row.update(status="error", error_stage=stage, error_type=type(exc).__name__)
            if answers:
                row.update(citations_valid=False, human_approval=False, answer_type="error")
            if progress:
                print(f"  {stage}: {type(exc).__name__}; continuing", flush=True)
        row["latency_ms"] = round((time.perf_counter()-start)*1000, 3)
        rows.append(row)
    positive = [r for r in rows if "hit" in r]
    negative = [r for r in rows if "abstained" in r]
    summary = {name: statistics.mean(r[key] for r in positive) if positive else None for name,key in
               [("hit_rate","hit"),("recall_at_k","recall"),("precision_at_k","precision"),("mrr","reciprocal_rank")]}
    summary["abstention_rate"] = statistics.mean(r["abstained"] for r in negative) if negative else None
    summary["retrieval_evaluated"] = len(positive)+len(negative)
    summary["failed_cases"] = sum(r["status"]=="error" for r in rows)
    summary["timeout_cases"] = sum(r.get("error_type") in {"ReadTimeout","ConnectTimeout","WriteTimeout","PoolTimeout","TimeoutException"} for r in rows)
    summary["mean_latency_ms"] = round(statistics.mean(r["latency_ms"] for r in rows),3)
    times = sorted(r["latency_ms"] for r in rows)
    summary["p95_latency_ms"] = times[max(0, (95*len(times)+99)//100-1)]
    if answers:
        summary["citation_validity_rate"] = statistics.mean(r["citations_valid"] for r in rows)
        summary["human_approval_rate"] = statistics.mean(r["human_approval"] for r in rows)
        summary["generated_answers"] = sum(r["answer_type"]=="generated" for r in rows)
        summary["excerpt_answers"] = sum(r["answer_type"]=="retrieved_excerpts" for r in rows)
    return dict(provider=kb.provider, backend=kb.backend, k=k, cases=len(rows),
                latency_scope="end_to_end" if answers else "retrieval", summary=summary, rows=rows)

def write_report(report, output):
    output.mkdir(parents=True, exist_ok=True)
    (output/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    e = lambda value: html.escape(str(value))
    cards = "".join(f"<article><small>{e(key.replace('_',' '))}</small><strong>{e(round(value,4) if isinstance(value,float) else value)}</strong></article>" for key,value in report["summary"].items())
    rows = "".join("<tr>" + "".join(f"<td>{e(v)}</td>" for v in (r["id"], ", ".join(r["expected"]) or "Abstain", ", ".join(r["retrieved"]) or "None", r.get("hit",r.get("abstained")),r["latency_ms"],r.get("citations_valid","Not run"), r.get("error_stage","") + ": " + r["error_type"] if r["status"]=="error" else "OK")) + "</tr>" for r in report["rows"])
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AVITECHNO RAG Evaluation</title>
<style>body{{font:15px system-ui;background:#101b2b;color:#e8f1fb;margin:0 auto;max-width:1100px;padding:24px}}h1{{color:#80d9ef}}section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}}article{{background:#1e3047;padding:16px;border:1px solid #40546d;border-radius:12px}}small{{display:block;color:#b5cadb}}strong{{font-size:25px}}table{{border-collapse:collapse;width:100%;background:#1e3047}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #40546d}}.scroll{{overflow:auto}}p{{line-height:1.6}}</style>
<h1>AVITECHNO | RAG evaluation</h1><p>{e(report['provider'])} / {e(report['backend'])} · {report['cases']} labelled queries · top {report['k']} · {e(report['latency_scope'])}</p>
<section>{cards}</section><h2>Case results</h2><div class="scroll"><table><thead><tr><th>Case</th><th>Expected</th><th>Retrieved</th><th>Hit / abstained</th><th>Milliseconds</th><th>Valid citations</th><th>Status</th></tr></thead><tbody>{rows}</tbody></table></div><p>Failed retrieval cases are excluded from ranking metrics; failed generation cases retain retrieval results and count as failed answer checks. Latency includes failed requests. Citation validity is structural, not factual faithfulness. Small hand-labelled lab benchmark; not a production accuracy claim.</p></html>"""
    (output/"index.html").write_text(page, encoding="utf-8")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true", help="Also call answer generation (slower in API mode)")
    parser.add_argument("--k", type=int, default=3, choices=range(1,11))
    parser.add_argument("--gate", action="store_true", help="Apply lab retrieval regression thresholds")
    parser.add_argument("--output", type=Path, default=ROOT/"artifacts"/"rag-evaluation")
    parser.add_argument("--limit", type=int, help="Run only the first N cases for a smoke test")
    args = parser.parse_args()
    if args.limit is not None and (args.limit<1 or args.gate):
        parser.error("--limit must be positive and cannot be combined with --gate")
    cases = json.loads((ROOT/"data/rag_eval.json").read_text(encoding="utf-8"))
    if args.limit is not None:
        cases = cases[:args.limit]
    report = evaluate(KnowledgeBase(), cases, args.k, args.answers, progress=True)
    write_report(report, args.output)
    print(json.dumps(report["summary"], indent=2))
    print("Report:", args.output)
    if args.gate:
        s=report["summary"]
        passed=s["failed_cases"]==0 and s["hit_rate"] is not None and s["mrr"] is not None and s["abstention_rate"] is not None and s["hit_rate"]>=.85 and s["mrr"]>=.70 and s["abstention_rate"]>=.66
        if args.answers:
            passed=passed and s["citation_validity_rate"]==1 and s["human_approval_rate"]==1
        print("RAG REGRESSION GATE", "PASSED" if passed else "FAILED")
        return 0 if passed else 1
    if report["summary"]["failed_cases"]:
        print("RAG EVALUATION COMPLETED WITH ERRORS; inspect report.")
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
