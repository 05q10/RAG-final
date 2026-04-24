# phase3/scorer.py

import re
from typing import List

from schema.node import Node
from phase3.models import NodeScore


class Scorer:
    """
    Computes final Path-Level Confidence (PLC)
    using LLM score + structural heuristics.
    """

    def __init__(self):

        # weights

        self.llm_weight = 0.8

        self.keyword_weight = 0.1

        self.heading_weight = 0.1

    # =========================
    # MAIN FUNCTION
    # =========================

    def compute_plc(
        self,
        query: str,
        node: Node,
        llm_score: float
    ) -> float:

        keyword_score = self._keyword_overlap(
            query,
            node
        )

        heading_score = self._heading_match(
            query,
            node
        )

        plc = (
            self.llm_weight * llm_score
            + self.keyword_weight * keyword_score
            + self.heading_weight * heading_score
        )

        return self._clamp(plc)

    # =========================
    # KEYWORD OVERLAP
    # =========================

    def _keyword_overlap(
        self,
        query: str,
        node: Node
    ) -> float:

        query_words = set(
            self._tokenize(query)
        )

        text = (
            (node.text or "")
            + " "
            + (node.summary or "")
        )

        node_words = set(
            self._tokenize(text)
        )

        if not query_words:

            return 0.0

        overlap = query_words.intersection(
            node_words
        )

        return len(overlap) / len(query_words)

    # =========================
    # HEADING MATCH
    # =========================

    def _heading_match(
        self,
        query: str,
        node: Node
    ) -> float:

        query_words = set(
            self._tokenize(query)
        )

        heading_words = set(
            self._tokenize(node.text or "")
        )

        if not heading_words:

            return 0.0

        overlap = query_words.intersection(
            heading_words
        )

        if overlap:

            return 1.0

        return 0.0

    # =========================
    # TOKENIZE
    # =========================

    def _tokenize(
        self,
        text: str
    ) -> List[str]:

        words = re.findall(
            r"\b\w+\b",
            text.lower()
        )

        return words

    # =========================
    # CLAMP
    # =========================

    def _clamp(
        self,
        value: float
    ) -> float:

        return max(
            0.0,
            min(1.0, value)
        )