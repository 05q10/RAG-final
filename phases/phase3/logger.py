# phase3/logger.py

import json
import os
from datetime import datetime


class TraversalLogger:

    """
    Records traversal decisions
    for debugging and auditability.
    """

    def __init__(self):

        self.logs = []

        self.start_time = datetime.now()

        os.makedirs(
            "logs",
            exist_ok=True
        )

    # =========================
    # LOG STEP
    # =========================

    def log_step(
        self,
        step,
        node,
        candidates,
        selected
    ):

        entry = {
            "step": step,
            "current_node_id": node.id if node else None,
            "current_node": node.text if node else None,
            "candidates": candidates,
            "selected_id": selected.id if selected else None,
            "selected": selected.text if selected else None,
            "timestamp": datetime.now().isoformat()
        }

        self.logs.append(entry)

    # =========================
    # SAVE LOG
    # =========================

    def save(self):

        filename = datetime.now().strftime(
            "logs/traversal_%Y%m%d_%H%M%S.json"
        )

        with open(
            filename,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                self.logs,
                f,
                indent=2
            )

        print(
            "Traversal log saved:",
            filename
        )