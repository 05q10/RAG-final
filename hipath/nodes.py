from hipath import compat  # noqa: F401
from langchain_core.runnables import RunnableConfig

from utils.tree import load_tree as _load_tree
from phase3.traversal import TraversalEngine
from phase4.backtracker import Backtracker
from phase4.verifier import Verifier
from phase4.image_loader import ImageLoader

from hipath.config import cfg
from hipath.registry import get_ctx

# Verifier statuses that mean the model call itself failed (not "no info on this page")
ERROR_STATUSES = {"api_error", "image_limit_exceeded", "input_too_large"}


def load_tree(state, config: RunnableConfig):
    """Load the paper's tree and create the live objects for this run."""
    c = cfg(config)
    ctx = get_ctx(state["run_id"])

    ctx.root = _load_tree(f"trees/{state['paper']}.json")
    ctx.traversal_engine = TraversalEngine()
    ctx.backtracker = Backtracker(max_attempts=c["max_attempts"])
    ctx.verifier = Verifier()
    ctx.image_loader = ImageLoader(paper_name=state["paper"])

    return {
        "all_images": [],
        "considered_pages": [],
        "best": None,
        "stop_reason": None,
    }


def traverse(state, config: RunnableConfig):
    """Phase 3: run the hierarchical traversal once and pick the first node."""
    ctx = get_ctx(state["run_id"])

    result = ctx.traversal_engine.traverse(ctx.root, state["question"])
    ctx.traversal_result = result
    ctx.best_node = result.best_node

    node = result.best_node
    return {
        "node_id": node.id if node else None,
        "page_start": result.page_start,
        "page_end": result.page_end,
    }


def verify(state, config: RunnableConfig):
    """One attempt: register the visit, load images, verify, track best partial."""
    ctx = get_ctx(state["run_id"])
    node = ctx.best_node

    # no candidate node left
    if node is None:
        return {"stop_reason": "no_candidate_node",
                "verification": {"need_more_context": True, "useful": False}}

    ctx.backtracker.register_visit(node)
    attempt_number = ctx.backtracker.attempts

    page_start, page_end = state["page_start"], state["page_end"]

    # accumulate pages and images (deduped, same as your original)
    considered = list(state["considered_pages"])
    if page_start is not None and page_end is not None:
        for p in range(page_start, page_end + 1):
            if p not in considered:
                considered.append(p)

    all_images = list(state["all_images"])
    for img in ctx.image_loader.load_images(page_start, page_end):
        if img not in all_images:
            all_images.append(img)

    # verify
    if state["multi_page"]:
        v = ctx.verifier.verify_batched(state["question"], all_images, max_images_per_call=2)
    else:
        v = ctx.verifier.verify(state["question"], all_images)

    # a failed model call is an error, not "no information on this page"
    if v.get("status") in ERROR_STATUSES:
        return {
            "all_images": all_images,
            "considered_pages": considered,
            "verification": v,
            "stop_reason": "api_error",
        }

    # track best useful partial answer
    best = state["best"]
    if v.get("useful", False):
        if best is None or v.get("confidence", 0) >= best["confidence"]:
            best = {
                "verification": v,
                "confidence": v.get("confidence", 0),
                "node_id": node.id,
                "page_start": page_start,
                "page_end": page_end,
                "images": list(all_images),
            }

    return {
        "all_images": all_images,
        "considered_pages": considered,
        "best": best,
        "verification": v,
        "visited_nodes": [{
            "paper_name": node.paper_name, "node_id": node.id, "node_type": node.type,
            "page_start": node.page_start, "page_end": node.page_end, "text": node.text,
        }],
        "attempts": [{
            "attempt": attempt_number,
            "node_id": node.id,
            "page_start": page_start,
            "page_end": page_end,
            "considered_pages": list(considered),
            "accumulated_images": list(all_images),
            "verified_images": v.get("verified_images", all_images[-2:]),
            "batches_verified": v.get("batches_verified", 1),
            "verification": v,
        }],
    }


def backtrack(state, config: RunnableConfig):
    """Pull the next path from the queue, as your original loop did."""
    ctx = get_ctx(state["run_id"])

    next_path = ctx.backtracker.next_path(ctx.traversal_engine.queue)
    if next_path is None:
        return {"stop_reason": "queue_exhausted"}

    node = next_path.node
    ctx.best_node = node
    return {
        "node_id": node.id,
        "page_start": node.page_start,
        "page_end": node.page_end,
    }


def finalize(state, config: RunnableConfig):
    """Decide success / partial_success / failed / error."""
    v = state.get("verification") or {}
    best = state.get("best")
    stop = state.get("stop_reason")

    # model call failed (e.g. rate limit): record as an error, not as an answer
    if stop == "api_error":
        return {
            "status": "error",
            "stop_reason": "api_error",
            "final_answer": "",
            "confidence": 0.0,
            "limitations": str(v.get("limitations", ""))[:300],
        }

    sufficient = not v.get("need_more_context", True)

    if sufficient and stop is None:
        stop = "verified_sufficient_multi_page" if state["multi_page"] else "verified_sufficient_single_leaf"
        return {
            "status": "success",
            "stop_reason": stop,
            "final_answer": v.get("answer", ""),
            "confidence": v.get("confidence", 0.0),
            "limitations": v.get("limitations", ""),
        }

    if stop is None:
        stop = "max_attempts_reached"

    if best is not None:
        bv = best["verification"]
        return {
            "status": "partial_success",
            "stop_reason": f"partial_{stop}",
            "final_answer": bv.get("answer", ""),
            "confidence": best["confidence"],
            "limitations": bv.get("limitations", "Answer incomplete"),
        }

    return {
        "status": "failed",
        "stop_reason": f"abstained_{stop}",
        "final_answer": "",
        "confidence": 0.0,
        "limitations": "No useful information found",
    }