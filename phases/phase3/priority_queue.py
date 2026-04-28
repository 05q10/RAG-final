# phase3/priority_queue.py

import heapq
from typing import List, Optional
from phase3.models import Path


class PriorityQueue:
    """
    Max-priority queue for traversal paths.

    Always returns the path with the highest cumulative score.
    """

    def __init__(self, max_size: int = 1000):

        self.heap: List = []

        self.max_size = max_size

    # =========================
    # PUSH PATH
    # =========================

    def push(self, path: Path):

        """
        Insert a new path into the queue.
        """

        # Use negative score to simulate max-heap
        item = (-path.cumulative_score, path)

        heapq.heappush(self.heap, item)

        # Prevent unlimited growth
        if len(self.heap) > self.max_size:

            heapq.heappop(self.heap)

    # =========================
    # POP BEST PATH
    # =========================

    def pop(self) -> Optional[Path]:

        """
        Remove and return the highest-scoring path.
        """

        if not self.heap:
            return None

        _, path = heapq.heappop(self.heap)

        return path

    # =========================
    # CHECK EMPTY
    # =========================

    def is_empty(self) -> bool:

        return len(self.heap) == 0

    # =========================
    # SIZE
    # =========================

    def size(self) -> int:

        return len(self.heap)

    # =========================
    # CLEAR
    # =========================

    def clear(self):

        self.heap.clear()

    # =========================
    # GET TOP K PATHS (SAFE)
    # =========================

    def get_top_k(self, k: int):

        """
        Return top-k highest scoring paths
        without modifying the queue.
        """

        if not self.heap:
            return []

        # Copy heap safely
        temp = sorted(
            self.heap,
            key=lambda x: x[0]
        )

        top_items = temp[:k]

        return [

            path

            for _, path in top_items
        ]