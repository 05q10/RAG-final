"""
Combine all individual document trees into a single combined tree.

Creates a new root at level -1, with each document tree's root as a child.
Adds a `paper_name` attribute to every node in every tree.
"""

import json
import os
import uuid


def add_paper_name(node, paper_name):
    """Recursively add `paper_name` to a node and all its descendants."""
    node["paper_name"] = paper_name
    for child in node.get("children", []):
        add_paper_name(child, paper_name)


def combine_trees(trees_dir, output_path):
    """
    Load all tree JSONs from `trees_dir`, inject `paper_name` into every node,
    and combine them under a single level -1 root.
    """
    tree_files = sorted(
        f for f in os.listdir(trees_dir) if f.endswith(".json")
    )

    children = []
    for filename in tree_files:
        filepath = os.path.join(trees_dir, filename)
        paper_name = os.path.splitext(filename)[0]  # e.g. "1607.01759"

        with open(filepath, "r", encoding="utf-8") as f:
            tree = json.load(f)

        # tag every node with the paper name
        add_paper_name(tree, paper_name)
        children.append(tree)

    # build the combined root at level -1
    combined_root = {
        "id": str(uuid.uuid4()),
        "type": "heading",
        "text": "COMBINED_ROOT",
        "level": -1,
        "page_start": None,
        "page_end": None,
        "summary": None,
        "embedding": None,
        "paper_name": "combined",
        "children": children,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(combined_root, f, indent=2, ensure_ascii=False)

    print(f"Combined {len(children)} trees into {output_path}")


if __name__ == "__main__":
    root_dir = os.path.dirname(os.path.abspath(__file__))
    trees_dir = os.path.join(root_dir, "trees")
    output_path = os.path.join(root_dir, "trees", "combined_tree.json")

    combine_trees(trees_dir, output_path)
