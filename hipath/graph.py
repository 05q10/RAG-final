import uuid
from langgraph.graph import StateGraph, START, END

from hipath.state import QueryState
from hipath.config import cfg
from hipath.registry import get_ctx
from hipath.nodes import load_tree, traverse, verify, backtrack, finalize


def init(state, config):
    """Fill in defaults so Studio only needs paper + question."""
    return {
        "run_id": state.get("run_id") or str(uuid.uuid4())[:8],
        "multi_page": state.get("multi_page", False),
        "min_evidence_pages": state.get("min_evidence_pages", 2),
    }


def route_after_verify(state, config):
    """Replaces your `while backtracker.can_continue()` loop."""
    c = cfg(config)
    ctx = get_ctx(state["run_id"])
    v = state.get("verification") or {}

    if state.get("stop_reason"):                      # e.g. no_candidate_node
        return "finalize"

    enough = (
        (not state["multi_page"])
        or len(state["all_images"]) >= state["min_evidence_pages"]
        or not ctx.backtracker.can_continue()
    )
    if not v.get("need_more_context", True) and enough:
        return "finalize"                             # verified sufficient

    if not c["use_backtracking"] or not ctx.backtracker.can_continue():
        return "finalize"                             # out of attempts / ablation
    return "backtrack"


def route_after_backtrack(state, config):
    return "finalize" if state.get("stop_reason") == "queue_exhausted" else "verify"


g = StateGraph(QueryState)
g.add_node("init", init)
g.add_node("load_tree", load_tree)
g.add_node("traverse", traverse)
g.add_node("verify", verify)
g.add_node("backtrack", backtrack)
g.add_node("finalize", finalize)

g.add_edge(START, "init")
g.add_edge("init", "load_tree")
g.add_edge("load_tree", "traverse")
g.add_edge("traverse", "verify")
g.add_conditional_edges("verify", route_after_verify,
                        {"finalize": "finalize", "backtrack": "backtrack"})
g.add_conditional_edges("backtrack", route_after_backtrack,
                        {"finalize": "finalize", "verify": "verify"})
g.add_edge("finalize", END)

query_graph = g.compile()