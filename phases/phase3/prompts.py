from typing import List
from schema.node import Node


def build_scoring_prompt(
    query: str,
    children: List[Node]
) -> str:

    lines = []

    lines.append(
        "You are a document navigation agent."
    )

    lines.append(
        "Assign probability (0 to 1) that each node contains the answer."
    )

    lines.append(
        "Return JSON only."
    )

    lines.append("")
    lines.append(
        f"USER QUERY:\n{query}"
    )

    lines.append("")
    lines.append(
        "CHILD NODES:"
    )

    for child in children:

        lines.append("")

        lines.append(
            f"Node ID: {child.id}"
        )

        lines.append(
            f"Heading: {child.text}"
        )

        summary = child.summary or ""

        lines.append(
            f"Summary: {summary}"
        )

    lines.append("")
    lines.append(
        "Output format:"
    )

    lines.append(
        """
[
  {
    "node_id": "...",
    "score": 0.0,
    "reason": "..."
  }
]
"""
    )

    return "\n".join(lines)