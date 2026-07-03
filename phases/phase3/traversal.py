# phase3/traversal.py

from typing import List

from schema.node import Node

from phase3.models import (
    Path,
    TraversalResult,
    TraversalState
)

from phase3.priority_queue import PriorityQueue
from phase3.agent import Agent
from phase3.scorer import Scorer
from phase3.logger import TraversalLogger

from phase3.config import (
    TOP_K,
    MAX_DEPTH,
    CONFIDENCE_THRESHOLD
)


class TraversalEngine:

    """
    Core Phase-3 traversal logic.

    Implements:

    - multi-path traversal
    - priority queue search
    - confidence-based routing
    - deterministic fallback behavior
    """

    def __init__(self):

        self.agent = Agent()

        self.scorer = Scorer()

        self.queue = PriorityQueue()

        self.state = TraversalState()

        self.logger = TraversalLogger()

    # =====================================
    # MAIN ENTRY POINT
    # =====================================

    def traverse(
        self,
        root: Node,
        query: str
    ) -> TraversalResult:

        # Reset runtime state

        self.queue.clear()

        self.state = TraversalState()

        # Create initial path

        root_path = Path(
            cumulative_score=1.0,
            node=root,
            path_nodes=[root]
        )

        self.queue.push(root_path)

        # =====================================
        # TRAVERSAL LOOP
        # =====================================

        while not self.queue.is_empty():

            current_path = self.queue.pop()

            self.state.steps_taken += 1

            node = current_path.node

            self.state.explored_node_ids.add(
                node.id
            )

            # ---------------------------------
            # STOP IF LEAF
            # ---------------------------------

            if self._is_leaf(node):

                return self._build_result(
                    node,
                    current_path
                )

            # ---------------------------------
            # DEPTH LIMIT
            # ---------------------------------

            if current_path.depth >= MAX_DEPTH:

                continue

            children = node.children

            if not children:

                continue

            # =====================================
            # SCORE CHILDREN
            # =====================================

            scores = self.agent.score_children(
                query,
                children
            )

            score_map = {
                s.node_id: s
                for s in scores
            }

            all_paths = []

            candidates_log = []

            # =====================================
            # PROCESS EACH CHILD
            # =====================================

            for child in children:

                if child.id not in score_map:

                    continue

                llm_score = score_map[
                    child.id
                ].score

                plc = self.scorer.compute_plc(
                    query,
                    child,
                    llm_score
                )

                candidates_log.append(
                    {
                        "node_id": child.id,
                        "heading": child.text,
                        "score": round(plc, 4)
                    }
                )

                new_path = current_path.extend(
                    child,
                    plc
                )

                all_paths.append(new_path)

            # -------------------------------------
            # NO PATHS SAFETY
            # -------------------------------------

            if not all_paths:

                self.logger.log_step(
                    step=self.state.steps_taken,
                    node=node,
                    candidates=candidates_log,
                    selected=None
                )

                continue

            # -------------------------------------
            # SORT BY SCORE
            # -------------------------------------

            all_paths.sort(
                key=lambda p: p.cumulative_score,
                reverse=True
            )

            # =====================================
            # KEEP TOP-K PATHS ALWAYS
            # =====================================

            filtered_paths = all_paths[:TOP_K]

            selected_node = filtered_paths[0].node

            # -------------------------------------
            # LOG STEP
            # -------------------------------------

            self.logger.log_step(
                step=self.state.steps_taken,
                node=node,
                candidates=candidates_log,
                selected=selected_node
            )

            # -------------------------------------
            # PUSH PATHS INTO QUEUE
            # -------------------------------------

            for path in filtered_paths:

                self.queue.push(path)

                self.state.paths_explored += 1

        # =====================================
        # FAILURE CASE
        # =====================================

        self.logger.save()

        return TraversalResult(

            best_node=None,

            best_score=0.0,

            best_path=[],

            visited_nodes=list(
                self.state.explored_node_ids
            ),

            steps_taken=self.state.steps_taken,

            success=False,

            message="No suitable node found.",

            node_id=None,

            page_start=None,

            page_end=None
        )

    # =====================================
    # LEAF CHECK
    # =====================================

    def _is_leaf(
        self,
        node: Node
    ) -> bool:

        return len(node.children) == 0

    # =====================================
    # BUILD RESULT
    # =====================================

    def _build_result(
        self,
        node: Node,
        path: Path
    ) -> TraversalResult:

        self.logger.save()

        return TraversalResult(

            best_node=node,

            best_score=path.cumulative_score,

            best_path=path.path_nodes,

            visited_nodes=list(
                self.state.explored_node_ids
            ),

            steps_taken=self.state.steps_taken,

            success=True,

            message="Leaf node reached.",

            node_id=node.id,

            page_start=node.page_start,

            page_end=node.page_end
        )