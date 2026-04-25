# phase4/run_query.py

import sys
import json
import os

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


def run_query_pipeline(paper_name, query, is_json=False, reason=False):

    tree_path = f"trees/{paper_name}.json"

    if reason:

        print("\nQuery:")

        print(query)

        print("\nLoading tree...")

    try:

        root = load_tree(tree_path)

    except Exception as e:

        print(

            "Failed to load tree:",

            str(e)

        )

        sys.exit(1)

    if reason:

        print("Tree loaded.")

        print("\nRunning system...")

    controller = Controller(
        paper_name=paper_name
    )

    result = controller.run(

        root,

        query

    )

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

    from phase3.traversal import TraversalEngine
    from phase4.image_loader import ImageLoader
    from phase4.verifier import Verifier
    from phase4.backtracker import Backtracker

    traversal_engine = TraversalEngine()

    result = traversal_engine.traverse(
        root,
        query
    )

    queue = traversal_engine.queue

    backtracker = Backtracker(max_attempts=5)

    answerability_threshold = 0.6

    verifier = Verifier()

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

        images = image_loader.load_images(
            page_start,
            page_end
        )

        # Verify

        verification = verifier.verify(
            query,
            images
        )

        print(
            "Verification:",
            verification
        )

        # Acceptance rule

        if (

            verification["can_answer"]

            and

            verification[
                "answerability"
            ]
            >=
            answerability_threshold

        ):

            return {

                "success": True,

                "answer":
                verification["answer"] or "",

                "confidence":
                verification["confidence"],

                "answerability":
                verification["answerability"],

                "completeness":
                verification["completeness"],

                "limitations":
                verification["limitations"],

                "paper_name":
                paper_name,

                "node_id":
                node.id,

                "page_start":
                page_start,

                "page_end":
                page_end,

                "attempts":
                attempt_number
            }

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

    # Failure case

    result = {

        "success": False,

        "answer": "",

        "confidence": 0.0,

        "reason":
        "No answer found in documents",

        "attempts":
        backtracker.attempts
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