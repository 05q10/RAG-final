# phase3/models.py

from dataclasses import dataclass, field
from typing import List, Optional, Set
from schema.node import Node


# =========================
# 1) NODE SCORE
# =========================

@dataclass
class NodeScore:
    """
    Score assigned by the LLM to a child node.
    """

    node_id: str
    score: float
    reason: str

    def __post_init__(self):
        # clamp score between 0 and 1
        self.score = max(0.0, min(1.0, self.score))


# =========================
# 2) PATH
# =========================

@dataclass(order=True)
class Path:
    """
    Represents one traversal path in the tree.
    """

    cumulative_score: float
    node: Node = field(compare=False)
    path_nodes: List[Node] = field(default_factory=list, compare=False)

    def __post_init__(self):
        self.depth = len(self.path_nodes)

    def extend(self, child: Node, child_score: float):
        """
        Create a new path extended with a child node.
        """

        new_score = self.cumulative_score * child_score

        new_path_nodes = self.path_nodes + [child]

        return Path(
            cumulative_score=new_score,
            node=child,
            path_nodes=new_path_nodes
        )

    def path_text(self):

        return " → ".join(
            n.text for n in self.path_nodes
            if n.text
        )


# =========================
# 3) TRAVERSAL STATE
# =========================

@dataclass
class TraversalState:
    """
    Global runtime state of traversal.
    """

    priority_queue: list = field(default_factory=list)

    explored_node_ids: Set[str] = field(default_factory=set)

    best_node: Optional[Node] = None

    best_score: float = 0.0

    steps_taken: int = 0

    paths_explored: int = 0


# =========================
# 4) TRAVERSAL RESULT
# =========================

@dataclass
class TraversalResult:
    """
    Final output of Phase 3 traversal.
    """

    best_node: Optional[Node]

    best_score: float

    best_path: List[Node]

    visited_nodes: List[str]

    steps_taken: int

    success: bool

    message: str
    
    node_id: Optional[str] = None

    page_start: Optional[int] = None

    page_end: Optional[int] = None