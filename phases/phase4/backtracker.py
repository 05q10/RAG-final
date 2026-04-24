# phase4/backtracker.py


class Backtracker:

    """
    Deterministic retry controller.

    Responsibilities:

    - Prevent duplicate node visits
    - Prevent duplicate page visits
    - Control max attempts
    - Provide next valid path
    """

    def __init__(self, max_attempts=5):

        self.max_attempts = max_attempts

        self.attempts = 0

        self.visited_nodes = set()

        self.visited_pages = set()

    # =========================
    # REGISTER VISIT
    # =========================

    def register_visit(self, node):

        if node is None:

            return

        self.attempts += 1

        self.visited_nodes.add(
            node.id
        )

        if node.page_start is not None:

            self.visited_pages.add(
                node.page_start
            )

    # =========================
    # CAN CONTINUE
    # =========================

    def can_continue(self):

        return self.attempts < self.max_attempts

    # =========================
    # NEXT PATH
    # =========================

    def next_path(self, queue):

        """
        Returns next unvisited path.

        Skips:

        - visited nodes
        - visited pages
        """

        while not queue.is_empty():

            candidate = queue.pop()

            node = candidate.node

            if node.id in self.visited_nodes:

                continue

            if (
                node.page_start
                in self.visited_pages
            ):

                continue

            return candidate

        return None

    # =========================
    # STATUS
    # =========================

    def status(self):

        return {

            "attempts": self.attempts,

            "visited_nodes":
            len(self.visited_nodes),

            "visited_pages":
            len(self.visited_pages),

            "remaining_attempts":
            self.max_attempts
            - self.attempts
        }