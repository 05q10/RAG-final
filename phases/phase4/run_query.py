# phase4/run_query.py

import sys
import json
import os
import uuid

# =========================
# ADD PROJECT ROOT TO PATH
# =========================

CURRENT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROJECT_ROOT = os.path.dirname(
    CURRENT_DIR
)

sys.path.append(PROJECT_ROOT)

import argparse
import json
import sys

from utils.tree import load_tree
from phase4.controller import Controller
from phase3.traversal import TraversalEngine
from phase4.image_loader import ImageLoader
from phase4.verifier import Verifier
from phase4.backtracker import Backtracker


def format_natural_output(result):

    if not result["success"]:

        print("\nNo answer found in the document.")

        print(
            f"Attempts made: {result['attempts']}"
        )

        return

    print("\nAnswer:\n")

    print(result["answer"])

    if result.get("limitations"):

        print("\nLimitations:\n")

        print(result["limitations"])

    print("\n---")

    print(
        f"Confidence: {result['confidence']}"
    )

    print(
        f"Attempts: {result['attempts']}"
    )

    print(
        f"Pages: {result['page_start']} to {result['page_end']}"
    )


def run_query_pipeline(paper_name, query, is_json=False, reason=False, multi_page=False, min_evidence_pages=2):

    tree_path = f"trees/{paper_name}.json"

    if reason:
        print("\nQuery:")
        print(query)
        print("\nLoading tree...")

    try:
        root = load_tree(tree_path)

    except Exception as e:
        print("Failed to load tree:", str(e))
        sys.exit(1)

    if reason:
        print("Tree loaded.")
        print("\nRunning traversal...")

    traversal_engine = TraversalEngine()

    result = traversal_engine.traverse(root, query)

    queue = traversal_engine.queue
    

    visited_nodes_data = []


    backtracker = Backtracker(max_attempts=5)
    verifier = Verifier()

    all_images = []
    considered_pages = []
    best_verification = None
    best_confidence = -1
    best_node = None
    best_images = []
    backtracking_trace = []
    stop_reason = None

    while backtracker.can_continue():

        node = result.best_node
        if node is None:
            print("No node available.")
            stop_reason = "no_candidate_node"
            break

        visited_nodes_data.append({
            "paper_name": node.paper_name,
            "node_id": node.id,
            "node_type": node.type,
            "page_start": node.page_start,
            "page_end": node.page_end,
            "text": node.text
        })

        backtracker.register_visit(node)

        attempt_number = backtracker.attempts

        page_start = result.page_start
        page_end = result.page_end
        if page_start is not None and page_end is not None:
            for p in range(page_start, page_end + 1):
                if p not in considered_pages:
                    considered_pages.append(p)

        print(f"\nAttempt {attempt_number}")
        print(f"Paper: {paper_name}")
        print(f"Checking pages: {page_start} to {page_end}")

        # Load images
        image_loader = ImageLoader(paper_name=paper_name)

        new_images = image_loader.load_images(page_start, page_end)

        for img in new_images:
            if img not in all_images:
                all_images.append(img)

        images = all_images

        # Verify (batched when multi_page=True so >2 pages are not silently dropped)
        if multi_page:
            verification = verifier.verify_batched(query, images, max_images_per_call=2)
        else:
            verification = verifier.verify(query, images)

        print("Verification:", verification)
        
        backtracking_trace.append({
            "attempt": attempt_number,
            "node_id": node.id if node else None,
            "page_start": page_start,
            "page_end": page_end,
            "considered_pages": list(considered_pages),
            "accumulated_images": list(images),
            "verified_images": verification.get("verified_images", images[-2:]),
            "batches_verified": verification.get("batches_verified", 1),
            "verification": verification
        })

        # Track best partial
        if verification.get("useful", False):
            if verification.get("confidence", 0) >= best_confidence:
                best_confidence = verification.get("confidence", 0)
                best_verification = verification
                best_node = node
                best_images = list(images)

        # ✅ SUCCESS
        enough_pages_gathered = (not multi_page) or (len(all_images) >= min_evidence_pages) or (not backtracker.can_continue())
        if not verification["need_more_context"] and enough_pages_gathered:
            stop_reason = "verified_sufficient_multi_page" if multi_page else "verified_sufficient_single_leaf"

            os.makedirs("result_logs", exist_ok=True)

            log_id = str(uuid.uuid4())[:8]
            log_path = os.path.join("result_logs", f"query_{log_id}.json")

            log_data = {
                "query": query,
                "final_answer": verification.get("answer", ""),
                "confidence": verification.get("confidence", 0.0),
                "limitations": verification.get("limitations", ""),
                "attempts": attempt_number,
                "paper_name": paper_name,
                "final_pages": images,
                "considered_pages": considered_pages,
                "used_in_final_answer": verification.get("verified_images", images[-2:]),
                "stop_reason": stop_reason,
                "multi_page": multi_page,
                "visited_nodes": visited_nodes_data,
                "status": "success"
            }

            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(log_data, f, indent=2, ensure_ascii=False)

            result = {
                "success": True,
                "answer": verification.get("answer", ""),
                "confidence": verification.get("confidence", 0.0),
                "limitations": verification.get("limitations", ""),
                "useful": verification.get("useful", False),
                "need_more_context": verification.get("need_more_context", False),
                "paper_name": paper_name,
                "node_id": node.id,
                "page_start": page_start,
                "page_end": page_end,
                "considered_pages": considered_pages,
                "accumulated_pages": list(images),
                "used_in_final_answer": verification.get("verified_images", images[-2:]),
                "stop_reason": stop_reason,
                "attempts": attempt_number,
                "log_path": log_path,
                "trace": traversal_engine.logger.logs,
                "backtracking": backtracking_trace
            }

            if is_json:
                print(json.dumps(result, indent=2))
            else:
                format_natural_output(result)

            return result

        # 🔁 Backtrack
        print("Backtracking...")

        next_path = backtracker.next_path(queue)

        if next_path is None:
            print("No more paths available.")
            stop_reason = "queue_exhausted"
            break

        next_node = next_path.node

        result.best_node = next_node
        result.page_start = next_node.page_start
        result.page_end = next_node.page_end

    if stop_reason is None:
        stop_reason = "max_attempts_reached"

    # ===============================
    # PARTIAL SUCCESS
    # ===============================

    if best_verification is not None:

        os.makedirs("result_logs", exist_ok=True)

        log_id = str(uuid.uuid4())[:8]
        log_path = os.path.join("result_logs", f"query_{log_id}.json")

        log_data = {
            "query": query,
            "final_answer": best_verification.get("answer", ""),
            "confidence": best_confidence,
            "limitations": best_verification.get("limitations", ""),
            "attempts": backtracker.attempts,
            "paper_name": paper_name,
            "final_pages": best_images,
            "considered_pages": considered_pages,
            "used_in_final_answer": best_verification.get("verified_images", best_images[-2:]),
            "stop_reason": f"partial_{stop_reason}",
            "multi_page": multi_page,
            "visited_nodes": visited_nodes_data,
            "status": "partial_success"
        }

        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log_data, f, indent=2, ensure_ascii=False)

        result = {
            "success": True,
            "answer": best_verification.get("answer", ""),
            "confidence": best_confidence,
            "limitations": best_verification.get("limitations", "Answer incomplete"),
            "paper_name": paper_name,
            "node_id": best_node.id,
            "page_start": best_node.page_start,
            "page_end": best_node.page_end,
            "considered_pages": considered_pages,
            "accumulated_pages": list(best_images),
            "used_in_final_answer": best_verification.get("verified_images", best_images[-2:]),
            "stop_reason": f"partial_{stop_reason}",
            "attempts": backtracker.attempts,
            "log_path": log_path,
            "trace": traversal_engine.logger.logs,
            "backtracking": backtracking_trace
        }

        if is_json:
            print(json.dumps(result, indent=2))
        else:
            format_natural_output(result)

        return result

    # ===============================
    # FAILURE
    # ===============================

    os.makedirs("result_logs", exist_ok=True)

    log_id = str(uuid.uuid4())[:8]
    log_path = os.path.join("result_logs", f"query_{log_id}.json")

    log_data = {
        "query": query,
        "final_answer": "",
        "confidence": 0.0,
        "limitations": "No useful information found",
        "attempts": backtracker.attempts,
        "considered_pages": considered_pages,
        "stop_reason": f"abstained_{stop_reason}",
        "multi_page": multi_page,
        "visited_nodes": visited_nodes_data,
        "status": "failed"
    }

    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=2, ensure_ascii=False)

    result = {
        "success": False,
        "answer": "",
        "confidence": 0.0,
        "reason": "No answer found in document",
        "considered_pages": considered_pages,
        "accumulated_pages": list(all_images),
        "used_in_final_answer": [],
        "stop_reason": f"abstained_{stop_reason}",
        "attempts": backtracker.attempts,
        "log_path": log_path,
        "trace": traversal_engine.logger.logs,
        "backtracking": backtracking_trace
    }

    if is_json:
        print(json.dumps(result, indent=2))
    else:
        format_natural_output(result)

    return result

def run_query_on_combined(query, is_json=False, reason=False):

    tree_path = "trees/combined_tree.json"

    if reason:

        print("\nQuery:")

        print(query)

        print("\nLoading combined tree...")

    try:

        root = load_tree(tree_path)

    except Exception as e:

        print(

            "Failed to load combined tree:",
            str(e)
        )
        sys.exit(1)

    if reason:

        print("Combined tree loaded.")
        print("\nRunning traversal...")

    

    traversal_engine = TraversalEngine()

    result = traversal_engine.traverse(
        root,
        query
    )

    queue = traversal_engine.queue

    top_paths = queue.get_top_k(5)

    top_nodes_data = []

    for path in top_paths:

        n = path.node

        top_nodes_data.append({

            "paper_name": n.paper_name,

            "page_start": n.page_start,

            "page_end": n.page_end,

            "text": n.text
        })

    backtracker = Backtracker(max_attempts=5)

    # answerability_threshold = 0.6

    verifier = Verifier()
    all_images = []
    best_verification = None
    best_confidence = -1
    best_node = None
    best_images = []

    while backtracker.can_continue():

        node = result.best_node

        if node is None:

            print("No node available.")

            break

        # Get paper_name from the node itself

        paper_name = node.paper_name

        if paper_name is None:

            print(
                "Node missing paper_name, "
                "cannot resolve images."
            )

            break

        backtracker.register_visit(node)

        attempt_number = backtracker.attempts

        page_start = result.page_start

        page_end = result.page_end

        print(
            f"\nAttempt {attempt_number}"
        )

        print(
            f"Paper: {paper_name}"
        )

        print(
            f"Checking pages: "
            f"{page_start} to {page_end}"
        )

        # Load images using node's paper_name

        image_loader = ImageLoader(
            paper_name=paper_name
        )

        new_images = image_loader.load_images(
            page_start,
            page_end
        )


        for img in new_images:

            if img not in all_images:

                all_images.append(img)

        images = all_images

        # Verify

        verification = verifier.verify(
            query,
            images
        )

        print(
            "Verification:",
            verification
        )
        # Track best partial answer

        if verification.get("useful", False):

            if verification.get("confidence", 0) > best_confidence:

                best_confidence = verification.get(
                    "confidence",
                    0
                )

                best_verification = verification

                best_node = node

                best_images = list(images)

        # Progressive acceptance rule

        if not verification["need_more_context"]:

            os.makedirs("result_logs", exist_ok=True)

            log_id = str(uuid.uuid4())[:8]

            log_path = os.path.join(
                "result_logs",
                f"query_{log_id}.json"
            )

            log_data = {

                "query":
                query,

                "final_answer":
                verification.get(
                    "answer",
                    ""
                ),

                "confidence":
                verification.get(
                    "confidence",
                    0.0
                ),

                "limitations":
                verification.get(
                    "limitations",
                    ""
                ),

                "attempts":
                attempt_number,

                "paper_name":
                paper_name,

                "final_pages":
                images,

                "top_nodes":
                top_nodes_data,

                "status":
                "success"
            }

            with open(log_path, "w", encoding="utf-8") as f:

                json.dump(
                    log_data,
                    f,
                    indent=2,
                    ensure_ascii=False
                )
            result = {

                "success": True,

                "answer":
                verification.get(
                    "answer",
                    ""
                ),

                "confidence":
                verification.get(
                    "confidence",
                    0.0
                ),

                "limitations":
                verification.get(
                    "limitations",
                    ""
                ),

                "useful":
                verification.get(
                    "useful",
                    False
                ),

                "need_more_context":
                verification.get(
                    "need_more_context",
                    False
                ),

                "paper_name":
                paper_name,

                "node_id":
                node.id,

                "page_start":
                page_start,

                "page_end":
                page_end,

                "attempts":
                attempt_number,

                "log_path": log_path
            }

            # ALWAYS PRINT FINAL RESULT

            if is_json:

                print(
                    json.dumps(
                        result,
                        indent=2
                    )
                )

            else:

                format_natural_output(
                    result
                )

            return result

        # Backtrack

        print("Backtracking...")

        next_path = backtracker.next_path(
            queue
        )

        if next_path is None:

            print(
                "No more paths available."
            )

            break

        next_node = next_path.node

        result.best_node = next_node

        result.page_start = (
            next_node.page_start
        )

        result.page_end = (
            next_node.page_end
        )

    
    # ===============================
    # FALLBACK: RETURN BEST PARTIAL ANSWER
    # ===============================

    if best_verification is not None:

        os.makedirs(
            "result_logs",
            exist_ok=True
        )

        log_id = str(uuid.uuid4())[:8]

        log_path = os.path.join(
            "result_logs",
            f"query_{log_id}.json"
        )

        log_data = {

            "query":
            query,

            "final_answer":
            best_verification.get(
                "answer",
                ""
            ),

            "confidence":
            best_confidence,

            "limitations":
            best_verification.get(
                "limitations",
                ""
            ),

            "attempts":
            backtracker.attempts,

            "paper_name":
            best_node.paper_name,

            "final_pages":
            best_images,

            "top_nodes":
            top_nodes_data,

            "status":
            "partial_success"
        }

        with open(
            log_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                log_data,
                f,
                indent=2,
                ensure_ascii=False
            )

        result = {

            "success": True,

            "answer":
            best_verification.get(
                "answer",
                ""
            ),

            "confidence":
            best_confidence,

            "limitations":
            best_verification.get(
                "limitations",
                "Answer incomplete"
            ),

            "paper_name":
            best_node.paper_name,

            "node_id":
            best_node.id,

            "page_start":
            best_node.page_start,

            "page_end":
            best_node.page_end,

            "attempts":
            backtracker.attempts,

            "log_path": log_path
        }

        if is_json:

            print(
                json.dumps(
                    result,
                    indent=2
                )
            )

        else:

            format_natural_output(
                result
            )

        return result


    # ===============================
    # TRUE FAILURE (no useful content)
    # ===============================

    os.makedirs(
        "result_logs",
        exist_ok=True
    )

    log_id = str(uuid.uuid4())[:8]

    log_path = os.path.join(
        "result_logs",
        f"query_{log_id}.json"
    )

    log_data = {

        "query":
        query,

        "final_answer":
        "",

        "confidence":
        0.0,

        "limitations":
        "No useful information found in explored nodes",

        "attempts":
        backtracker.attempts,

        "top_nodes":
        top_nodes_data,

        "status":
        "failed"
    }

    with open(
        log_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            log_data,
            f,
            indent=2,
            ensure_ascii=False
        )

    result = {

        "success": False,
        "answer": "",
        "confidence": 0.0,
        "reason":
        "No answer found in documents",
        "attempts":
        backtracker.attempts,
        "log_path": log_path
    }

    if is_json:

        print(
            json.dumps(
                result,
                indent=2
            )
        )

    else:

        format_natural_output(
            result
        )

    return result


def main():

    parser = argparse.ArgumentParser(

        description=(
            "Run query against HiPath-RAG system"
        )
    )

    parser.add_argument(
        "query",
        type=str,
        help="User query"
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Return JSON output"
    )

    parser.add_argument(
        "--reason",
        action="store_true",
        help="Print internal process"
    )

    args = parser.parse_args()

    query = args.query

    if args.reason:
        print("\nQuery:")
        print(query)
        print("\nLoading tree...")
    try:
        root = load_tree("tree.json")

    except Exception as e:
        print(
            "Failed to load tree:",
            str(e)
        )

        sys.exit(1)

    if args.reason:
        print("Tree loaded.")
        print("\nRunning system...")

    controller = Controller()

    result = controller.run(
        root,
        query
    )

    if args.json:
        print(
            json.dumps(
                result,
                indent=2
            )
        )

    else:

        format_natural_output(
            result
        )


if __name__ == "__main__":

    main()