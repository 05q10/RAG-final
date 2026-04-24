# phase3/run_query.py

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

# =========================
# IMPORTS
# =========================

from extract_tree import load_tree
from phase3.traversal import TraversalEngine


def print_path(path):

    print("\nPATH:\n")

    for node in path:

        text = node.text or "[no text]"

        print("-", text)


def run_query(query):

    print("\nQUERY:")

    print(query)

    print("\nLoading tree...")

    root = load_tree("tree.json")

    print("Tree loaded.")

    print("\nRunning traversal...\n")

    engine = TraversalEngine()

    result = engine.traverse(
        root,
        query
    )

    print("SUCCESS:", result.success)

    print("STEPS:", result.steps_taken)

    print("BEST SCORE:",
          round(result.best_score, 4))

    if result.success:

        print("\nPAGE RANGE:")

        print(
            f"Pages: {result.page_start} to {result.page_end}"
        )

        print_path(result.best_path)

    else:

        print("\nNo suitable node found.")

    return result


def run_query_json(query):

    result = run_query(query)

    output = {

        "success": result.success,

        "score": result.best_score,

        "node_id": result.node_id,

        "page_start": result.page_start,

        "page_end": result.page_end,

        "steps": result.steps_taken,

        "path": [

            node.text

            for node in result.best_path
        ]
    }

    print("\nJSON OUTPUT:\n")

    print(
        json.dumps(
            output,
            indent=2
        )
    )


def main():

    if len(sys.argv) < 2:

        print(
            "Usage:\n"
            "python phase3/run_query.py "
            "\"your question\""
        )

        return

    query = sys.argv[1]

    if "--json" in sys.argv:

        run_query_json(query)

    else:

        run_query(query)


if __name__ == "__main__":

    main()