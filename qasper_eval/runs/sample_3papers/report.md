# HiPath-RAG QASPER Evaluation Report (test split)

- **Generated:** 2026-12-10T21:29:36
- **Split:** `test`
- **Vision model (`call_llama_vision`):** `qwen/qwen3.8-27b`
- **Text model (`call_llama`):** `openai/gpt-oss-20b`
- **Examples processed:** 6 (across 3 paper(s))
- **Completed without pipeline error:** 6 / 6
- **Average latency per query:** 11.24s
- **Mapped evidence predictions:** 1 / 6

## Official QASPER Metrics (`qasper_evaluator.py`)

```json
{
  "Answer F1": 0.25132710426828075,
  "Answer F1 by type": {
    "extractive": 0.21428571428571427,
    "abstractive": 0.2698477992595639,
    "boolean": 0.0,
    "none": 0.0
  },
  "Evidence F1": 0.3333333333333333,
  "Missing predictions": 0
}
```

## Answerable vs. Unanswerable Breakdown

| Subset | Count | Answer F1 | Evidence F1 |
| :--- | :---: | :---: | :---: |
| **Answerable** | 5 | 0.2153 | 0.2000 |
| **Unanswerable** (`any_unanswerable=True`) | 1 | 0.4314 | 1.0000 |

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
- **HiPath-RAG Answer:** 'The ANTISCAM dataset consists of 100 dialogues containing 3,044 sentences.'
- **Pages / Attempts / Status:** 9–9 | attempts=1 | status=completed
- **Error:** None

### `1911.10742` / `cc8b4ed3985f9bfbe1b5d7761b31d9bd6a965444`
- **Question:** How is intent annotated?
- **Reference:** ['using a role-playing task on the Amazon Mechanical Turk platform and collecting typed conversations', 'Separate on-task and off task intents and annotate on task for data set specific intents, while annotating  off task intents with a fixed set of general intents.', 'On-task dialog are annotated as on-task intents , the other dialog are annotated as pre-defined off-task intents.', 'separate on-task and off-task intents, on-task intents are key actions that can vary among different tasks, we need to specifically define on-task intents for each task, off-task content is too general to design task-specific intents, we choose common dialog acts as the categories', 'we design a hierarchical intent annotation scheme for non-collaborative tasks. We first separate on-task and off-task intents. As on-task intents are key actions that can vary among different tasks, we need to specifically define on-task intents for each task. On the other hand, since off-task content is too general to design task-specific intents, we choose common dialog acts as the categories. , In the intent annotation scheme shown in Table TABREF2, we list the designed intent annotation scheme for the newly collected AntiScam dataset and the PersuasionForGood dataset. We first define on-task intents for the datasets, which are key actions in the task. Since our AntiScam focuses on understanding and reacting towards elicitations, we define elicitation, providing_information and refusal as on-task intents. In the PersuasionForGood dataset, we define nine on-task intents in Table TABREF2 based on the original PersuasionForGood dialog act annotation scheme, For specific tasks, we also design a semantic slot annotation scheme for annotating sentences based on their semantic content. We identify 13 main semantic slots in the anti-scam task, for example, credit card numbers. We present a detailed semantic slot annotation in Table TABREF3. Following BIBREF1, we segment each conversation turn into single sentences and then annotate each sentence rather than turns.', 'using a hierarchical scheme where on-task intents uses task-related intents for representation and off-task intents chooses dialog acts that convey the syntax information']
- **HiPath-RAG Answer:** 'Intent is annotated by two expert annotators with linguistic training who annotated 3,044 sentences in 100 dialogues, achieving an averaged weighted kappa value of 0.874.'
- **Pages / Attempts / Status:** 9–9 | attempts=1 | status=completed
- **Error:** None

### `1911.10742` / `f7662b11e87c1e051e13799413f3db459ac3e19c`
- **Question:** What are the baselines outperformed by this work?
- **Reference:** ['TransferTransfo and Hybrid ', 'TransferTransfo,  hybrid model', 'TransferTransfo, Hybrid', 'TransferTransfo, Hybrid', 'TransferTransfo The vanilla TransferTransfo framework, Hybrid Following BIBREF4 yu2017learning, we also build a hybrid dialog system by combining vanilla TransferTransfo and MISSA', 'TransferTransfo, Hybrid']
- **HiPath-RAG Answer:** 'Unanswerable'
- **Pages / Attempts / Status:** None–None | attempts=2 | status=unanswered
- **Error:** None

### `1911.10742` / `b584739622d0c53830e60430b13fd3ae6ff43669`
- **Question:** What are the evaluation metrics and criteria used to evaluate the model performance?
- **Reference:** ['Perplexity, Response-Intent Prediction (RIP), Response-Slot Prediction (RSP), Extended Response-Intent Prediction (ERIP) , Extended Response-Slot Prediction (ERSP) , Fluency, Coherence , Engagement, Dialog length , Task Success Score (TaskSuc)', 'Perplexity , Response-Intent Prediction (RIP), Response-Slot Prediction (RSP), Extended Response-Intent Prediction (ERIP), Extended Response-Slot Prediction (ERSP), Fluency , Coherence , Engagement , Dialog length (Length) , Task Success Score (TaskSuc)', "Fluency Fluency is used to explore different models' language generation quality.\n\nCoherence Different from single sentence's fluency, coherence focuses more on the logical consistency between sentences in each turn.\n\nEngagement In the anti-scam scenario, one of our missions is to keep engaging with the attackers to waste their time. So we directly ask volunteers (attackers) to what extend they would like to continue chatting with the system.\n\nDialog length (Length) Engagement is a subjective metric. Anti-scam system's goal is to engage user in the conversation longer in order to limit their harm to other potential victims. So we count the dialog length as another metric to evaluate system performance.\n\nTask Success Score (TaskSuc) The other goal of the anti-scam system is to elicit attacker's personal information. We count the average type of information (name, address and phone number) that the system obtained from attackers as the task success score.", 'Automatic evaluation metrics (Perplexity (PPl), Response-Intent Prediction (RIP), Response-Slot Prediction(RSP), Extended Response-Intent Prediction(ERIP),  Extended Response-Slot Prediction (ERSP)) and Human Evaluation Metrics (Fluency, Coherence, Engagement, Lenhth, TaskSuc)', 'Automatic metrics used: Perplexity, RIP, RSP, ERIP ERSP.\nHuman evaluation metrics used: Fluency, Coherence, Engagement, Dialog length and Task Success Score.']
- **HiPath-RAG Answer:** 'Unanswerable'
- **Pages / Attempts / Status:** None–None | attempts=1 | status=unanswered
- **Error:** None

### `1904.09131` / `2849c2944c47cf1de62b539c5d3c396a3e8d283a`
- **Question:** What is the accuracy of this model compared to sota?
- **Reference:** ['Unanswerable', 'The model improves the state of the art performance for the ISTEX dataset (F1 micro: 0.870, F1 macro: 0.858) and for the Microposts 2016 dataset (F1 micro:  0.087).', 'The micro and macro f1-scores of this model are 0.482 and 0.399 on the AIDA-CoNLL dataset, 0.087 and 0.515 on the Microposts 2016 dataset, 0.870 and 0.858 on the ISTEX-1000 dataset, 0.335 and 0.310 on the RSS-500 dataset', 'The accuracy ', 'Unanswerable']
- **HiPath-RAG Answer:** 'The model achieves an F1 score of 0.725 on the AIDA dataset, 0.531 on the ISTEX-1000 dataset, and 0.870 on the OpenTapioca dataset.'
- **Pages / Attempts / Status:** 8–8 | attempts=1 | status=completed
- **Error:** None

## Reproduction Command
```bash
python qasper_eval/run_qasper_eval.py --split test --limit 6 --max-papers 3 --fetch-pdfs --output-dir qasper_eval\runs\sample_3papers
```