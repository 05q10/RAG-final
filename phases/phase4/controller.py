# phase4/controller.py

from phase3.traversal import TraversalEngine
from phase4.image_loader import ImageLoader
from phase4.verifier import Verifier
from phase4.backtracker import Backtracker


class Controller:

    """
    Phase-4 orchestration engine.

    Coordinates:

    traversal
    verification
    deterministic backtracking
    """

    def __init__(self, paper_name):

        # Core components

        self.traversal_engine = TraversalEngine()

        self.image_loader = ImageLoader(
            paper_name=paper_name
        )

        self.verifier = Verifier()

        self.backtracker = Backtracker(
            max_attempts=5
        )

        # Accept partial answers

        self.answerability_threshold = 0.6

    # =====================================
    # MAIN PIPELINE
    # =====================================

    def run(
        self,
        root,
        query
    ):

        print("\nStarting traversal...\n")

        # Reset backtracker state

        self.backtracker = Backtracker(
            max_attempts=self.backtracker.max_attempts
        )

        # Run traversal once

        result = self.traversal_engine.traverse(
            root,
            query
        )

        queue = self.traversal_engine.queue

        # ===============================
        # RETRY LOOP
        # ===============================

        while self.backtracker.can_continue():

            node = result.best_node

            if node is None:

                print("No node available.")

                break

            # Register visit

            self.backtracker.register_visit(
                node
            )

            attempt_number = (
                self.backtracker.attempts
            )

            page_start = result.page_start

            page_end = result.page_end

            print(
                f"\nAttempt {attempt_number}"
            )

            print(
                f"Checking pages: {page_start} to {page_end}"
            )

            # ------------------------------
            # LOAD IMAGES
            # ------------------------------

            images = self.image_loader.load_images(
                page_start,
                page_end
            )

            # ------------------------------
            # VERIFY
            # ------------------------------

            verification = self.verifier.verify(
                query,
                images
            )

            print(
                "Verification:",
                verification
            )

            # ------------------------------
            # ACCEPTANCE RULE
            # ------------------------------

            if (

                verification["can_answer"]

                and

                verification[
                    "answerability"
                ]
                >=
                self.answerability_threshold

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

                    "node_id":
                    node.id,

                    "page_start":
                    page_start,

                    "page_end":
                    page_end,

                    "attempts":
                    attempt_number
                }

            # ------------------------------
            # BACKTRACK
            # ------------------------------

            print(
                "Backtracking..."
            )

            next_path = self.backtracker.next_path(
                queue
            )

            if next_path is None:

                print(
                    "No more paths available."
                )

                break

            # Move to next candidate

            next_node = next_path.node

            result.best_node = next_node

            result.page_start = (
                next_node.page_start
            )

            result.page_end = (
                next_node.page_end
            )

        # ===============================
        # FAILURE CASE
        # ===============================

        return {

            "success": False,

            "answer": "",

            "confidence": 0.0,

            "reason":
            "No answer found in document",

            "attempts":
            self.backtracker.attempts
        }