# HiPath-RAG QASPER Evaluation Report (test split)

- **Generated:** 2026-12-10T21:20:05
- **Split:** `test`
- **Vision model (`call_llama_vision`):** `qwen/qwen3.8-27b`
- **Text model (`call_llama`):** `openai/gpt-oss-20b`
- **Examples processed:** 2 (across 1 paper(s))
- **Completed without pipeline error:** 2 / 2
- **Average latency per query:** 9.37s
- **Mapped evidence predictions:** 0 / 2

## Official QASPER Metrics (`qasper_evaluator.py`)

```json
{
  "Answer F1": 0.3257142857142857,
  "Answer F1 by type": {
    "extractive": 0.5714285714285714,
    "abstractive": 0.08,
    "boolean": 0.0,
    "none": 0.0
  },
  "Evidence F1": 0.0,
  "Missing predictions": 0
}
```

## Answerable vs. Unanswerable Breakdown

| Subset | Count | Answer F1 | Evidence F1 |
| :--- | :---: | :---: | :---: |
| **Answerable** | 2 | 0.3257 | 0.0000 |
| **Unanswerable** (`any_unanswerable=True`) | 0 | 0.0000 | 0.0000 |

## Evidence-Alignment Limitations
- QASPER `evidence` annotations are exact paragraph strings from `full_text` or `FLOAT SELECTED: ...` captions.
- HiPath-RAG outputs `page_start`..`page_end` and `visited_nodes` (parsed from PDF page images), which may not align 1:1 with QASPER's XML/LaTeX-derived paragraphs.
- This adapter only emits `predicted_evidence` when a retrieved node's normalized text matches or directly substrings a QASPER paragraph; unaligned or failed queries emit `[]` and are never counted as correct evidence retrieval.

## Errors & Blockers
- None.

## Representative Examples
### `1911.10742` / `397a1e851aab41c455c2b284f5e4947500d797f0`
- **Question:** How big is the ANTISCAM dataset? 
- **Reference:** [' 3,044 sentences in 100 dialogs', '220 human-human dialogs', '220 human-human dialogs. , 3,044 sentences in 100 dialogs', '220 human-human dialogs. The average conversation length is 12.45 turns and the average utterance length is 11.13 words. ', '220 human-human dialogs', '3,044 sentences in 100 dialogs']
- **HiPath-RAG Answer:** 'The ANTISCAM dataset consists of 100 dialogs containing 3,044 sentences.'
- **Pages / Attempts / Status:** 9–9 | attempts=1 | status=completed
- **Error:** None

### `1911.10742` / `cc8b4ed3985f9bfbe1b5d7761b31d9bd6a965444`
- **Question:** How is intent annotated?
- **Reference:** ['using a role-playing task on the Amazon Mechanical Turk platform and collecting typed conversations', 'Separate on-task and off task intents and annotate on task for data set specific intents, while annotating  off task intents with a fixed set of general intents.', 'On-task dialog are annotated as on-task intents , the other dialog are annotated as pre-defined off-task intents.', 'separate on-task and off-task intents, on-task intents are key actions that can vary among different tasks, we need to specifically define on-task intents for each task, off-task content is too general to design task-specific intents, we choose common dialog acts as the categories', 'we design a hierarchical intent annotation scheme for non-collaborative tasks. We first separate on-task and off-task intents. As on-task intents are key actions that can vary among different tasks, we need to specifically define on-task intents for each task. On the other hand, since off-task content is too general to design task-specific intents, we choose common dialog acts as the categories. , In the intent annotation scheme shown in Table TABREF2, we list the designed intent annotation scheme for the newly collected AntiScam dataset and the PersuasionForGood dataset. We first define on-task intents for the datasets, which are key actions in the task. Since our AntiScam focuses on understanding and reacting towards elicitations, we define elicitation, providing_information and refusal as on-task intents. In the PersuasionForGood dataset, we define nine on-task intents in Table TABREF2 based on the original PersuasionForGood dialog act annotation scheme, For specific tasks, we also design a semantic slot annotation scheme for annotating sentences based on their semantic content. We identify 13 main semantic slots in the anti-scam task, for example, credit card numbers. We present a detailed semantic slot annotation in Table TABREF3. Following BIBREF1, we segment each conversation turn into single sentences and then annotate each sentence rather than turns.', 'using a hierarchical scheme where on-task intents uses task-related intents for representation and off-task intents chooses dialog acts that convey the syntax information']
- **HiPath-RAG Answer:** 'Intent is annotated by two expert annotators with linguistic training who labeled 3,044 sentences in 100 dialogues, achieving an averaged weighted kappa value of 0.874.'
- **Pages / Attempts / Status:** 9–9 | attempts=1 | status=completed
- **Error:** None

## Reproduction Command
```bash
python qasper_eval/run_qasper_eval.py --split test --limit 2 --max-papers 1 --fetch-pdfs --output-dir qasper_eval\runs\smoke_test_v2
```