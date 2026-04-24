# Phase 4 — Verification & Backtracking Engine

**HiPath-RAG: Grounded Multi-Path Retrieval with Vision-Based Answer Verification**

---

## Overview

**Phase 4** is the final decision layer of the HiPath-RAG system.
It takes candidate nodes discovered during traversal (Phase 3), retrieves the corresponding document pages as images, and uses a vision-language model to determine whether the query can be answered from the actual source content.

This phase ensures:

* Answers are grounded in document evidence
* Hallucinations are prevented
* Multiple candidate paths can be explored safely
* Failures are deterministic and explainable

In short:

```
Traversal finds candidates
Verifier checks evidence
Backtracker retries alternatives
Controller decides final answer
```

---

## Core Responsibilities of Phase 4

### 1. Evidence-Based Verification

Instead of trusting summaries, the system verifies answers directly from document pages.

```
Node selected → Page images retrieved → Vision model checks → Answer accepted or rejected
```

---

### 2. Safe Backtracking

If the first candidate does not contain sufficient information:

```
Attempt 1 → fail
Attempt 2 → next best node
Attempt 3 → next best node
Stop after max attempts
```

This ensures:

* No infinite loops
* No repeated page checks
* Deterministic termination

---

### 3. Hallucination Prevention

If the document does not contain the answer:

```
Result:
success: False
reason: No answer found in document
```

The system never fabricates answers.

---

## Architecture — Phase 4

```
User Query
     │
     ▼
Controller
     │
     ├── Traversal Engine (Phase 3)
     │        │
     │        ▼
     │   Candidate Node
     │
     ▼
Image Loader
     │
     ▼
Verifier (Vision Model)
     │
     ├── Answer Found → Return result
     │
     └── Not Found → Backtracker
                        │
                        ▼
                 Next Candidate
```

---

## Folder Structure

```
phase4/
│
├── controller.py
├── verifier.py
├── backtracker.py
├── image_loader.py
├── run_query.py
└── README.md
```

---

## File Responsibilities

### controller.py

**Main orchestration engine**

Responsibilities:

* Runs traversal
* Calls verifier
* Handles backtracking
* Returns final result

Execution loop:

```
while attempts < max_attempts:
    verify candidate
    if success:
        return answer
    else:
        backtrack
```

---

### verifier.py

**Vision-based answer validation**

Uses a vision-language model (e.g., Gemma Vision) to determine:

* Can the query be answered?
* How complete is the answer?
* What limitations exist?

Returns structured reasoning:

```
{
  "can_answer": True,
  "answerability": 0.8,
  "completeness": 0.5,
  "confidence": 0.71,
  "answer": "...",
  "limitations": "..."
}
```

---

### backtracker.py

**Retry and safety controller**

Responsibilities:

* Prevent duplicate node visits
* Prevent duplicate page visits
* Limit total attempts
* Provide next candidate path

Safety rules:

```
Never revisit the same node
Never revisit the same page
Never exceed max attempts
```

---

### image_loader.py

**Document evidence retrieval**

Converts node page ranges into image paths.

Example:

```
page_start: 12
page_end: 14
```

Becomes:

```
rag-paper/page-12.jpg
rag-paper/page-13.jpg
rag-paper/page-14.jpg
```

Safety features:

* Limits maximum pages per attempt
* Detects missing files
* Detects empty files


---

### run_query.py

**Command-line interface**

User-facing entry point.

Runs the complete system from terminal input.

---

## Execution Flow

```
User runs query
        │
        ▼
Controller starts traversal
        │
        ▼
Candidate node selected
        │
        ▼
Images loaded
        │
        ▼
Verifier checks evidence
        │
        ├── Success → Return answer
        │
        └── Failure → Backtrack
```

---

## CLI Usage

### Default Mode

```
python phase4/run_query.py "Explain the architecture of RAG."
```

Returns a natural-language answer.

---

### JSON Mode

```
python phase4/run_query.py "Explain RAG." --json
```

Returns structured output.

---

### Reasoning Mode

```
python phase4/run_query.py "Explain RAG." --reason
```

Shows internal decision process.

---

### Combined Mode

```
python phase4/run_query.py "Explain RAG." --json --reason
```

---

## Output Format

### Success Case

```
{
  "success": true,
  "answer": "...",
  "confidence": 0.71,
  "attempts": 1,
  "page_start": 12,
  "page_end": 12,
  "limitations": "..."
}
```

---

### Failure Case

```
{
  "success": false,
  "answer": "",
  "confidence": 0.0,
  "reason": "No answer found in document",
  "attempts": 4
}
```

---

## Safety Guarantees

The system enforces:

### Deterministic Termination

```
Attempts never exceed MAX_ATTEMPTS
```

### No Infinite Loops

```
Visited nodes tracked
Visited pages tracked
Queue exhaustion detected
```

### No Hallucinations

```
Answer returned only if supported by document evidence
```

### Controlled Resource Usage

```
Limited pages per attempt
Limited retries
Limited payload size
```

---

## Failure Handling

The system safely handles:

```
Missing answer
Missing image file
Large payload
Rate limits
Invalid model response
Empty document
Duplicate nodes
Duplicate pages
```

---

## Integration With Phase 3

Phase 3 provides:

```
Candidate nodes
Priority queue
Traversal paths
Confidence scores
```

Phase 4 provides:

```
Evidence verification
Retry logic
Answer validation
Final decision
```

---

## Design Principles

### Evidence Over Summaries

```
Never trust summaries alone
Always verify source content
```

### Safe Exploration

```
Explore multiple paths
Retry intelligently
Stop deterministically
```

### Transparent Reasoning

Every decision is explainable:

```
Which node was selected
Which pages were checked
Why the answer was accepted
Why the answer was rejected
```

---

## Summary

Phase 4 transforms the retrieval system from:

```
Search engine
```

into:

```
Grounded reasoning system
```

It ensures:

```
Correctness
Safety
Determinism
Explainability
Reliability
```

This is the layer that makes HiPath-RAG production-ready.
