# HiPath-RAG MMLongBench-Doc Evaluation Report

- **Generated:** 2026-12-10T21:57:18
- **Vision model:** `qwen/qwen3.8-27b` | **Text model:** `openai/gpt-oss-20b`
- **30-page cap enforced:** `True`
- **Examples:** 6 selected | **6 evaluated** | **0 unevaluated**

## Answer Quality (Evaluated Examples Only, Official `eval_score.py`)
- **Overall Acc:** 0.1667
- **Single-page Acc (n=0):** None
- **Cross-page Acc (n=3):** 0.0
- **Unanswerable Acc (n=3):** 0.3333

## Page-Evidence Localization (Answerable Evaluated Examples, 1-indexed)
- **Final-node Page Hit Rate:** 1.0
- **Any-visited-node Page Hit Rate:** 1.0
- **Mean Page Recall:** 0.3889
- **Mean Page F1:** 0.5556

## Per-Example Summary
| Benchmark ID | Doc (Pages) | Format | Gold Pages | Retrieved Pages | Eval Status | Ans Score | Page Hit |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2310.07609v1.pdf::q286` | `2310.07609v1.pdf` (10) | `Str` | `[2, 4, 5]` | `[5]` | evaluated | 0.0 | True |
| `2310.07609v1.pdf::q284` | `2310.07609v1.pdf` (10) | `None` | `[]` | `[]` | evaluated | 1.0 | None |
| `BRO-GL-MMONEY.pdf::q795` | `BRO-GL-MMONEY.pdf` (16) | `Int` | `[7, 8]` | `[8]` | evaluated | 0.0 | True |
| `BRO-GL-MMONEY.pdf::q793` | `BRO-GL-MMONEY.pdf` (16) | `None` | `[]` | `[6]` | evaluated | 0.0 | None |
| `ISEP_student_handbook_2020.pdf::q679` | `ISEP_student_handbook_2020.pdf` (24) | `Int` | `[3, 4, 5]` | `[3]` | evaluated | 0.0 | True |
| `ISEP_student_handbook_2020.pdf::q677` | `ISEP_student_handbook_2020.pdf` (24) | `None` | `[]` | `[3]` | evaluated | 0.0 | None |