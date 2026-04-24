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