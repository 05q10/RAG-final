from typing import TypedDict, Annotated, Optional
import operator


class QueryState(TypedDict):
    # inputs
    run_id: str
    paper: str
    question: str
    multi_page: bool
    min_evidence_pages: int

    # current candidate node
    node_id: Optional[str]
    page_start: Optional[int]
    page_end: Optional[int]

    # accumulated evidence (overwritten each step with the deduped list)
    all_images: list
    considered_pages: list

    # explainability traces (appended each attempt)
    visited_nodes: Annotated[list, operator.add]
    attempts: Annotated[list, operator.add]     # same content as your backtracking_trace

    # verification and best partial answer
    verification: Optional[dict]
    best: Optional[dict]                        # best useful verification so far
    stop_reason: Optional[str]

    # outputs
    status: Optional[str]                       # success | partial_success | failed
    final_answer: Optional[str]
    confidence: Optional[float]
    limitations: Optional[str]