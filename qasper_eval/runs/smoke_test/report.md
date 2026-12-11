# HiPath-RAG QASPER Evaluation Report (test split)

- **Generated:** 2026-12-10T21:12:10
- **Split:** `test`
- **Examples processed:** 2 (across 1 paper(s))
- **Completed without pipeline error:** 0 / 2
- **Average latency per query:** 0.00s
- **Mapped evidence predictions:** 0 / 2

## Official QASPER Metrics (`qasper_evaluator.py`)

```json
{
  "Answer F1": 0.0,
  "Answer F1 by type": {
    "extractive": 0.0,
    "abstractive": 0.0,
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
| **Answerable** | 2 | 0.0000 | 0.0000 |
| **Unanswerable** (`any_unanswerable=True`) | 0 | 0.0000 | 0.0000 |

## Evidence-Alignment Limitations
- QASPER `evidence` annotations are exact paragraph strings from `full_text` or `FLOAT SELECTED: ...` captions.
- HiPath-RAG outputs `page_start`..`page_end` and `visited_nodes` (parsed from PDF page images), which may not align 1:1 with QASPER's XML/LaTeX-derived paragraphs.
- This adapter only emits `predicted_evidence` when a retrieved node's normalized text matches or directly substrings a QASPER paragraph; unaligned or failed queries emit `[]` and are never counted as correct evidence retrieval.

## Errors & Blockers
- **2x:** `Phase 1/2 indexing failed: Error code: 404 - {'error': {'message': 'The model `qwen/qwen3.6-27b` does not exist or you do not have access to it.', 'type': 'invalid_request_error', 'code': 'model_not_found'}}`

## Representative Examples
### `1911.10742` / `397a1e851aab41c455c2b284f5e4947500d797f0`
- **Question:** How big is the ANTISCAM dataset? 
- **Reference:** [' 3,044 sentences in 100 dialogs', '220 human-human dialogs', '220 human-human dialogs. , 3,044 sentences in 100 dialogs', '220 human-human dialogs. The average conversation length is 12.45 turns and the average utterance length is 11.13 words. ', '220 human-human dialogs', '3,044 sentences in 100 dialogs']
- **HiPath-RAG Answer:** ''
- **Pages / Attempts / Status:** None–None | attempts=0 | status=error
- **Error:** Phase 1/2 indexing failed: Error code: 404 - {'error': {'message': 'The model `qwen/qwen3.6-27b` does not exist or you do not have access to it.', 'type': 'invalid_request_error', 'code': 'model_not_found'}}

### `1911.10742` / `cc8b4ed3985f9bfbe1b5d7761b31d9bd6a965444`
- **Question:** How is intent annotated?
- **Reference:** ['using a role-playing task on the Amazon Mechanical Turk platform and collecting typed conversations', 'Separate on-task and off task intents and annotate on task for data set specific intents, while annotating  off task intents with a fixed set of general intents.', 'On-task dialog are annotated as on-task intents , the other dialog are annotated as pre-defined off-task intents.', 'separate on-task and off-task intents, on-task intents are key actions that can vary among different tasks, we need to specifically define on-task intents for each task, off-task content is too general to design task-specific intents, we choose common dialog acts as the categories', 'we design a hierarchical intent annotation scheme for non-collaborative tasks. We first separate on-task and off-task intents. As on-task intents are key actions that can vary among different tasks, we need to specifically define on-task intents for each task. On the other hand, since off-task content is too general to design task-specific intents, we choose common dialog acts as the categories. , In the intent annotation scheme shown in Table TABREF2, we list the designed intent annotation scheme for the newly collected AntiScam dataset and the PersuasionForGood dataset. We first define on-task intents for the datasets, which are key actions in the task. Since our AntiScam focuses on understanding and reacting towards elicitations, we define elicitation, providing_information and refusal as on-task intents. In the PersuasionForGood dataset, we define nine on-task intents in Table TABREF2 based on the original PersuasionForGood dialog act annotation scheme, For specific tasks, we also design a semantic slot annotation scheme for annotating sentences based on their semantic content. We identify 13 main semantic slots in the anti-scam task, for example, credit card numbers. We present a detailed semantic slot annotation in Table TABREF3. Following BIBREF1, we segment each conversation turn into single sentences and then annotate each sentence rather than turns.', 'using a hierarchical scheme where on-task intents uses task-related intents for representation and off-task intents chooses dialog acts that convey the syntax information']
- **HiPath-RAG Answer:** ''
- **Pages / Attempts / Status:** None–None | attempts=0 | status=error
- **Error:** Phase 1/2 indexing failed: Error code: 404 - {'error': {'message': 'The model `qwen/qwen3.6-27b` does not exist or you do not have access to it.', 'type': 'invalid_request_error', 'code': 'model_not_found'}}

## Reproduction Command
```bash
python qasper_eval/run_qasper_eval.py --split test --limit 2 --max-papers 1 --fetch-pdfs --output-dir qasper_eval\runs\smoke_test
```