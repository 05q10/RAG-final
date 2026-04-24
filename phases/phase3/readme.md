# Phase 3 — Agentic Multi-Path Tree Traversal

## Overview
Phase 3 is the decision-making engine of the HiPath-RAG system. Its responsibility is to navigate a hierarchical document tree using an LLM agent, assign confidence scores to candidate branches, and identify the most likely node containing the answer to a user query.

Unlike traditional RAG systems that rely purely on vector similarity, this phase performs logical traversal over document structure using:

* **LLM reasoning**
* **Confidence scoring**
* **Multi-path exploration**
* **Deterministic backtracking**
* **Full decision logging**

The output of Phase 3 is **not the answer**. Instead, it returns:
* The selected node reference
* Page range of that node
* Traversal path
* Confidence score
* Audit log

This output becomes the input to **Phase 4 (verification)**.

---

## Core Concept
Phase 3 implements a **best-first search** over a document tree. At every step:

1.  The agent scores child nodes.
2.  Structural heuristics adjust confidence.
3.  Top-K candidate paths are stored.
4.  The highest-confidence path is explored.
5.  Alternatives remain available for backtracking.

The traversal stops when:
* A leaf node is reached
* Maximum depth is reached
* No valid candidates remain

---

## Directory Structure
```text
phase3/
│
├── agent.py
├── scorer.py
├── traversal.py
├── priority_queue.py
├── models.py
├── config.py
├── prompts.py
├── logger.py
├── run_query.py
└── README.md

```
### File Responsibilities

### `models.py`
Defines all data structures used in traversal.
**Key classes:**
* `NodeScore`
* `Path`
* `TraversalState`
* `TraversalResult`

This file establishes the system’s runtime schema.

### `priority_queue.py`
Implements the multi-path memory system.
* **Responsibilities:** Store candidate traversal paths, always return highest-confidence path, maintain deterministic ordering, and prevent unbounded memory growth.
* This is the backbone of backtracking.

### `agent.py`
Handles LLM communication.
* **Responsibilities:** Send query and node summaries to LLM, receive relevance scores, parse structured JSON responses, and retry on failure.
* **Current model:** Llama 3.1 8B via Groq

### `scorer.py`
Computes **Path-Level Confidence (PLC)**.
* **Responsibilities:** Combine LLM relevance score, keyword overlap, and heading match to output a final confidence score for each candidate node.

### `traversal.py`
The core traversal engine and the heart of Phase 3.
* **Responsibilities:** Navigate tree structure, evaluate children, maintain priority queue, apply confidence thresholds, select best path, and log decisions.

### `logger.py`
Records every decision made during traversal.
* **Responsibilities:** Store step-by-step decisions, track candidate scores, record selected node, and save logs to disk. This enables auditability and debugging.

### `config.py`
Central configuration file.
**Defines:**
* LLM model
* Confidence threshold
* Maximum depth
* Top-K candidate paths
* Retry limits

### `prompts.py`
Stores prompt templates used by the agent.
* **Responsibilities:** Build scoring prompt, format node summaries, and enforce structured output. Separates logic from prompt design.

### `run_query.py`
Command-line entry point.
* **Responsibilities:** Load tree, execute traversal, print results, and return structured output.
* **Example usage:**
    ```bash
    python phase3/run_query.py "What evaluation metrics are used?"
    ```
---

## Traversal Algorithm
1.  **Step 1** — Start at root
2.  **Step 3** — Score child nodes
3.  **Step 3** — Compute confidence
4.  **Step 4** — Store top candidates
5.  **Step 5** — Explore best path
6.  **Step 6** — Repeat until leaf

---

## Output Example
```json
{
  "success": true,
  "score": 0.51,
  "node_id": "...",
  "page_start": 12,
  "page_end": 12,
  "steps": 4,
  "path": [
    "ROOT",
    "VI. TASK AND EVALUATION",
    "B. Evaluation Target"
  ]
}
```
## Why Phase 3 Exists
Phase 3 answers the critical question: **Where is the answer likely located?**
It acts as a strategic navigator rather than a generator. It does **not** generate the final answer; that responsibility belongs to **Phase 4**.

## Key Guarantees
* **Deterministic traversal**
* **Multi-path exploration**
* **Confidence-based decisions**
* **Auditable execution**
* **No hallucinated answers**

## Next Phase
**Phase 4** performs verification using document images.
It determines: *Does this page actually contain the answer?*
Only then is an answer returned to the user.
