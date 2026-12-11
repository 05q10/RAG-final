"""
QASPER evaluation adapter for HiPath-RAG.

Reuses the existing HiPath-RAG pipeline (complete_paper.run_tree_pipeline,
phases.phase4.run_query.run_query_pipeline) and the official QASPER evaluator
(qasper_eval/data/qasper_evaluator.py).
"""

import argparse
import json
import os
import sys
import tarfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import fitz  # PyMuPDF

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = REPO_ROOT / "qasper_eval" / "data"
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))

SPLIT_URLS = {
    "test": (
        "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz",
        "qasper-test-v0.3.json",
    ),
    "dev": (
        "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
        "qasper-dev-v0.3.json",
    ),
    "train": (
        "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
        "qasper-train-v0.3.json",
    ),
}


def ensure_qasper_split(split: str) -> Path:
    """Download and extract the requested QASPER split if not already present."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    url, filename = SPLIT_URLS[split]
    json_path = DATA_DIR / filename
    if json_path.exists():
        return json_path

    tgz_name = url.rsplit("/", 1)[-1]
    tgz_path = DATA_DIR / tgz_name
    if not tgz_path.exists():
        print(f"Downloading {url} -> {tgz_path}...")
        urllib.request.urlretrieve(url, tgz_path)

    print(f"Extracting {tgz_path}...")
    with tarfile.open(tgz_path, "r:gz") as tar:
        tar.extractall(DATA_DIR)

    if not json_path.exists():
        raise FileNotFoundError(f"Expected {json_path} after extracting {tgz_path}")
    return json_path


def ensure_paper_pdf_and_images(paper_id: str, fetch_pdfs: bool, max_pages: int = 30) -> Dict[str, Any]:
    """
    Ensure PDF and rasterized page images exist in qasper/{paper_id}/
    matching app.py:upload_paper (100 DPI JPGs, 30-page hard cap).
    """
    folder_path = REPO_ROOT / "qasper" / paper_id
    pdf_path = folder_path / f"{paper_id}.pdf"
    existing_pages = sorted(folder_path.glob("page-*.jpg")) if folder_path.exists() else []

    if existing_pages:
        return {"status": "ready", "folder": str(folder_path), "num_pages": len(existing_pages)}

    if not pdf_path.exists():
        if not fetch_pdfs:
            return {"status": "missing_pdf", "error": f"PDF not found at {pdf_path} (use --fetch-pdfs to download from arXiv)"}
        folder_path.mkdir(parents=True, exist_ok=True)
        arxiv_url = f"https://arxiv.org/pdf/{paper_id}.pdf"
        try:
            req = urllib.request.Request(arxiv_url, headers={"User-Agent": "HiPath-RAG-QASPER-Eval/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp, open(pdf_path, "wb") as out:
                out.write(resp.read())
        except Exception as e:
            return {"status": "pdf_download_failed", "error": f"Failed to download {arxiv_url}: {e}"}

    try:
        doc = fitz.open(pdf_path)
        num_pages = len(doc)
    except Exception as e:
        return {"status": "pdf_read_failed", "error": f"Failed to open {pdf_path}: {e}"}

    if num_pages > max_pages:
        doc.close()
        return {
            "status": "exceeds_page_cap",
            "num_pages": num_pages,
            "error": f"PDF has {num_pages} pages, exceeding HiPath-RAG's {max_pages}-page cap (app.py:49).",
        }

    folder_path.mkdir(parents=True, exist_ok=True)
    for i in range(num_pages):
        page = doc.load_page(i)
        pix = page.get_pixmap(dpi=100)
        pix.save(str(folder_path / f"page-{i+1}.jpg"))
    doc.close()

    return {"status": "ready", "folder": str(folder_path), "num_pages": num_pages}


def normalize_ws(text: str) -> str:
    return " ".join((text or "").split()).strip().lower()


def map_retrieved_nodes_to_qasper_evidence(
    visited_nodes: List[Dict[str, Any]],
    paper_data: Dict[str, Any],
) -> List[str]:
    """
    Map HiPath-RAG retrieved node texts to QASPER full_text paragraphs
    only when there is a direct normalized match or high substring overlap.
    Never fabricates matches when no reliable alignment exists.
    """
    all_paragraphs: List[str] = []
    for sec in paper_data.get("full_text", []):
        for p in sec.get("paragraphs", []):
            if p and p.strip():
                all_paragraphs.append(p)

    matched: List[str] = []
    seen = set()
    for node in visited_nodes:
        ntext = normalize_ws(node.get("text", ""))
        if len(ntext) < 20:
            continue
        for para in all_paragraphs:
            ptext = normalize_ws(para)
            if not ptext:
                continue
            if ntext == ptext or (len(ntext) >= 40 and (ntext in ptext or ptext in ntext)):
                if para not in seen:
                    seen.add(para)
                    matched.append(para)
    return matched


def extract_reference_summary(qa_info: Dict[str, Any]) -> Dict[str, Any]:
    """Extract reference answers, evidence, and unanswerable flags from a QASPER QA item."""
    refs = []
    any_unanswerable = False
    all_unanswerable = True
    gold_evidence = []
    for ann in qa_info.get("answers", []):
        ans = ann.get("answer", {})
        is_unans = bool(ans.get("unanswerable", False))
        any_unanswerable = any_unanswerable or is_unans
        all_unanswerable = all_unanswerable and is_unans
        if is_unans:
            refs.append("Unanswerable")
        elif ans.get("extractive_spans"):
            refs.append(", ".join(ans["extractive_spans"]))
        elif ans.get("free_form_answer"):
            refs.append(ans["free_form_answer"])
        elif ans.get("yes_no") is True:
            refs.append("Yes")
        elif ans.get("yes_no") is False:
            refs.append("No")
        for ev in ans.get("evidence", []):
            if ev not in gold_evidence:
                gold_evidence.append(ev)
    return {
        "reference_answers": refs,
        "any_unanswerable": any_unanswerable,
        "all_unanswerable": all_unanswerable,
        "gold_evidence": gold_evidence,
    }


def compute_cost_estimate(data: Dict[str, Any], limit: Optional[int], max_papers: Optional[int]) -> Dict[str, Any]:
    """Estimate model calls without making any paid API requests."""
    papers = list(data.items())
    if max_papers is not None:
        papers = papers[:max_papers]

    num_questions = 0
    selected_papers = 0
    for _, pdata in papers:
        qas = pdata.get("qas", [])
        if limit is not None and num_questions >= limit:
            break
        selected_papers += 1
        for _ in qas:
            if limit is not None and num_questions >= limit:
                break
            num_questions += 1

    # Conservative estimates based on codebase:
    # Phase 1: ~12 pages/paper -> ~12 VLM calls/paper
    # Phase 2: ~30-50 summarize_node LLM calls/paper
    # Phase 3: ~4-8 traversal Agent LLM calls/question
    # Phase 4: 1-5 Verifier VLM calls/question (mean ~1.5-2.25 observed in repo)
    est_phase1_vlm = selected_papers * 12
    est_phase2_llm = selected_papers * 40
    est_phase3_llm = num_questions * 6
    est_phase4_vlm = int(num_questions * 1.8)

    return {
        "papers": selected_papers,
        "questions": num_questions,
        "estimated_phase1_vlm_calls": est_phase1_vlm,
        "estimated_phase2_llm_calls": est_phase2_llm,
        "estimated_phase3_llm_calls": est_phase3_llm,
        "estimated_phase4_vlm_calls": est_phase4_vlm,
        "estimated_total_calls": est_phase1_vlm + est_phase2_llm + est_phase3_llm + est_phase4_vlm,
    }


def write_markdown_report(
    report_path: Path,
    split: str,
    args: argparse.Namespace,
    records: List[Dict[str, Any]],
    official_metrics: Dict[str, Any],
    answerable_metrics: Dict[str, Any],
    unanswerable_metrics: Dict[str, Any],
    estimate: Dict[str, Any],
    repro_cmd: str,
):
    total = len(records)
    errors = [r for r in records if r.get("error")]
    skipped = [r for r in records if r.get("status") not in ("completed", "unanswered")]
    latencies = [r["latency_s"] for r in records if r.get("latency_s") is not None]
    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
    mapped_ev_count = sum(1 for r in records if r.get("predicted_evidence"))

    lines = [
        f"# HiPath-RAG QASPER Evaluation Report ({split} split)",
        "",
        f"- **Generated:** {datetime.now().isoformat(timespec='seconds')}",
        f"- **Split:** `{split}`",
        f"- **Vision model (`call_llama_vision`):** `{args.vision_model}`",
        f"- **Text model (`call_llama`):** `{args.text_model}`",
        f"- **Examples processed:** {total} (across {estimate['papers']} paper(s))",
        f"- **Completed without pipeline error:** {total - len(errors)} / {total}",
        f"- **Average latency per query:** {avg_lat:.2f}s",
        f"- **Mapped evidence predictions:** {mapped_ev_count} / {total}",
        "",
        "## Official QASPER Metrics (`qasper_evaluator.py`)",
        "",
        "```json",
        json.dumps(official_metrics, indent=2),
        "```",
        "",
        "## Answerable vs. Unanswerable Breakdown",
        "",
        "| Subset | Count | Answer F1 | Evidence F1 |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Answerable** | {answerable_metrics['count']} | {answerable_metrics['Answer F1']:.4f} | {answerable_metrics['Evidence F1']:.4f} |",
        f"| **Unanswerable** (`any_unanswerable=True`) | {unanswerable_metrics['count']} | {unanswerable_metrics['Answer F1']:.4f} | {unanswerable_metrics['Evidence F1']:.4f} |",
        "",
        "## Evidence-Alignment Limitations",
        "- QASPER `evidence` annotations are exact paragraph strings from `full_text` or `FLOAT SELECTED: ...` captions.",
        "- HiPath-RAG outputs `page_start`..`page_end` and `visited_nodes` (parsed from PDF page images), which may not align 1:1 with QASPER's XML/LaTeX-derived paragraphs.",
        "- This adapter only emits `predicted_evidence` when a retrieved node's normalized text matches or directly substrings a QASPER paragraph; unaligned or failed queries emit `[]` and are never counted as correct evidence retrieval.",
        "",
        "## Errors & Blockers",
    ]
    if errors:
        seen_errs = {}
        for r in errors:
            msg = str(r["error"])
            seen_errs[msg] = seen_errs.get(msg, 0) + 1
        for msg, cnt in seen_errs.items():
            lines.append(f"- **{cnt}x:** `{msg[:250]}`")
    else:
        lines.append("- None.")

    lines += [
        "",
        "## Representative Examples",
    ]
    for r in records[:5]:
        lines += [
            f"### `{r['paper_id']}` / `{r['question_id']}`",
            f"- **Question:** {r['question']}",
            f"- **Reference:** {r['reference_answers']}",
            f"- **HiPath-RAG Answer:** {r['predicted_answer']!r}",
            f"- **Pages / Attempts / Status:** {r.get('page_start')}–{r.get('page_end')} | attempts={r.get('attempts')} | status={r.get('status')}",
            f"- **Error:** {r.get('error')}",
            "",
        ]

    lines += [
        "## Reproduction Command",
        "```bash",
        repro_cmd,
        "```",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Evaluate HiPath-RAG on the official QASPER dataset.")
    parser.add_argument("--split", choices=["test", "dev", "train"], default="test")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of questions to evaluate.")
    parser.add_argument("--max-papers", type=int, default=None, help="Maximum number of papers to evaluate.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to store evaluation outputs.")
    parser.add_argument("--fetch-pdfs", action="store_true", help="Download missing arXiv PDFs and rasterize 100 DPI page images.")
    parser.add_argument("--text-evidence-only", action="store_true", help="Pass --text_evidence_only to official qasper_evaluator.py.")
    parser.add_argument("--dry-run-estimate", action="store_true", help="Estimate model calls without running the pipeline.")
    args = parser.parse_args()

    json_path = ensure_qasper_split(args.split)
    with open(json_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    estimate = compute_cost_estimate(dataset, args.limit, args.max_papers)
    if args.dry_run_estimate:
        print(json.dumps(estimate, indent=2))
        return

    run_name = f"qasper_{args.split}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "qasper_eval" / "runs" / run_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Import existing HiPath-RAG pipeline & official QASPER evaluator
    import inspect
    from models.groq import call_llama, call_llama_vision
    from complete_paper import run_tree_pipeline
    from phases.phase4.run_query import run_query_pipeline
    import qasper_evaluator

    args.vision_model = inspect.signature(call_llama_vision).parameters["model"].default
    args.text_model = inspect.signature(call_llama).parameters["model"].default

    gold_all = qasper_evaluator.get_answers_and_evidence(dataset, args.text_evidence_only)

    records: List[Dict[str, Any]] = []
    predictions_for_eval: Dict[str, Dict[str, Any]] = {}
    gold_subset: Dict[str, Any] = {}
    gold_ans_subset: Dict[str, Any] = {}
    gold_unans_subset: Dict[str, Any] = {}

    q_count = 0
    p_count = 0
    for paper_id, paper_data in dataset.items():
        if args.max_papers is not None and p_count >= args.max_papers:
            break
        if args.limit is not None and q_count >= args.limit:
            break
        p_count += 1

        tree_path = REPO_ROOT / "trees" / f"{paper_id}.json"
        pdf_prep = ensure_paper_pdf_and_images(paper_id, fetch_pdfs=args.fetch_pdfs)
        paper_error = None

        if not tree_path.exists():
            if pdf_prep["status"] != "ready":
                paper_error = pdf_prep.get("error", pdf_prep["status"])
            else:
                try:
                    run_tree_pipeline(pdf_prep["folder"])
                except Exception as e:
                    paper_error = f"Phase 1/2 indexing failed: {e}"
                if not tree_path.exists() and not paper_error:
                    paper_error = f"Tree not produced at {tree_path} (likely Phase 1 VLM failure)."

        for qa in paper_data.get("qas", []):
            if args.limit is not None and q_count >= args.limit:
                break
            q_count += 1

            qid = qa["question_id"]
            question = qa["question"]
            ref_info = extract_reference_summary(qa)
            gold_subset[qid] = gold_all[qid]
            if ref_info["any_unanswerable"]:
                gold_unans_subset[qid] = gold_all[qid]
            else:
                gold_ans_subset[qid] = gold_all[qid]

            t0 = time.time()
            rec: Dict[str, Any] = {
                "paper_id": paper_id,
                "question_id": qid,
                "question": question,
                **ref_info,
                "predicted_answer": "",
                "predicted_evidence": [],
                "retrieved_nodes": [],
                "page_start": None,
                "page_end": None,
                "confidence": 0.0,
                "attempts": 0,
                "backtracking": [],
                "latency_s": 0.0,
                "status": "error",
                "error": paper_error,
            }

            if paper_error is None:
                try:
                    res = run_query_pipeline(paper_id, question, is_json=False, reason=False)
                    rec["latency_s"] = round(time.time() - t0, 2)
                    rec["confidence"] = res.get("confidence", 0.0)
                    rec["attempts"] = res.get("attempts", 0)
                    rec["page_start"] = res.get("page_start")
                    rec["page_end"] = res.get("page_end")
                    rec["backtracking"] = res.get("backtracking", [])

                    # Load visited_nodes from query log if available
                    log_path = res.get("log_path")
                    visited_nodes = []
                    if log_path and os.path.exists(log_path):
                        with open(log_path, "r", encoding="utf-8") as lf:
                            visited_nodes = json.load(lf).get("visited_nodes", [])
                    rec["retrieved_nodes"] = visited_nodes
                    rec["predicted_evidence"] = map_retrieved_nodes_to_qasper_evidence(visited_nodes, paper_data)

                    bt_errors = [
                        b.get("verification", {}).get("limitations")
                        for b in rec["backtracking"]
                        if b.get("verification", {}).get("status") == "api_error"
                    ]
                    if res.get("success"):
                        rec["predicted_answer"] = res.get("answer", "")
                        rec["status"] = "completed"
                    else:
                        rec["predicted_answer"] = "Unanswerable" if not bt_errors else ""
                        rec["status"] = "unanswered" if not bt_errors else "api_error"
                        if bt_errors:
                            rec["error"] = bt_errors[0]
                except Exception as e:
                    rec["latency_s"] = round(time.time() - t0, 2)
                    rec["status"] = "pipeline_error"
                    rec["error"] = str(e)
            else:
                rec["latency_s"] = round(time.time() - t0, 2)

            predictions_for_eval[qid] = {
                "answer": rec["predicted_answer"],
                "evidence": rec["predicted_evidence"],
            }
            records.append(rec)

    # Save predictions.jsonl (official QASPER format) and per_example_results.jsonl
    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as pf:
        for qid, pred in predictions_for_eval.items():
            pf.write(json.dumps({"question_id": qid, "predicted_answer": pred["answer"], "predicted_evidence": pred["evidence"]}) + "\n")

    with open(out_dir / "per_example_results.jsonl", "w", encoding="utf-8") as rf:
        for r in records:
            rf.write(json.dumps(r, ensure_ascii=False) + "\n")

    official_metrics = qasper_evaluator.evaluate(gold_subset, predictions_for_eval)
    ans_metrics = qasper_evaluator.evaluate(gold_ans_subset, predictions_for_eval) if gold_ans_subset else {"Answer F1": 0.0, "Evidence F1": 0.0}
    ans_metrics["count"] = len(gold_ans_subset)
    unans_metrics = qasper_evaluator.evaluate(gold_unans_subset, predictions_for_eval) if gold_unans_subset else {"Answer F1": 0.0, "Evidence F1": 0.0}
    unans_metrics["count"] = len(gold_unans_subset)

    summary = {
        "split": args.split,
        "vision_model": args.vision_model,
        "text_model": args.text_model,
        "num_examples": len(records),
        "estimate": estimate,
        "official_metrics": official_metrics,
        "answerable_metrics": ans_metrics,
        "unanswerable_metrics": unans_metrics,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as sf:
        json.dump(summary, sf, indent=2)

    repro_cmd = f"python qasper_eval/run_qasper_eval.py --split {args.split}"
    if args.limit is not None:
        repro_cmd += f" --limit {args.limit}"
    if args.max_papers is not None:
        repro_cmd += f" --max-papers {args.max_papers}"
    if args.fetch_pdfs:
        repro_cmd += " --fetch-pdfs"
    if args.text_evidence_only:
        repro_cmd += " --text-evidence-only"
    repro_cmd += f" --output-dir {out_dir}"

    write_markdown_report(
        out_dir / "report.md",
        args.split,
        args,
        records,
        official_metrics,
        ans_metrics,
        unans_metrics,
        estimate,
        repro_cmd,
    )
    print(json.dumps(summary, indent=2))
    print(f"\nReport saved to {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
