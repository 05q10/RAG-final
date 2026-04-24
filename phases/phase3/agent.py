# phase3/agent.py

import json
import time
import os
import sys
from typing import List

# =========================
# ADD PROJECT ROOT TO PATH
# =========================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from schema.node import Node
from phase3.models import NodeScore
from phase3.prompts import build_scoring_prompt
from phase3.config import MAX_RETRIES

from models.groq import call_llama_no_system

class Agent:
    """
    LLM scoring agent using Groq Llama 3.1 8B.
    """

    def __init__(self):
        pass


    # =========================
    # MAIN SCORING FUNCTION
    # =========================

    def score_children(
        self,
        query: str,
        children: List[Node]
    ) -> List[NodeScore]:

        prompt = build_scoring_prompt(query, children)

        for attempt in range(MAX_RETRIES):
            time.sleep(2)
            try:

                response = self._call_llm(prompt)

                scores = self._parse_response(response)

                return scores

            except Exception as e:

                print(
                    f"Retry {attempt + 1} failed:",
                    str(e)
                )

        print(
            "WARNING: Agent failed after retries."
        )

        # fallback: assign neutral scores

        fallback_scores = []

        for child in children:

            fallback_scores.append(

                NodeScore(

                    node_id=child.id,

                    score=0.0,

                    reason="Fallback score due to rate limit"

                )

            )

        return fallback_scores

    # =========================
    # CALL LLM
    # =========================

    def _call_llm(self, prompt: str):

        return call_llama_no_system(prompt)

    # =========================
    # PARSE RESPONSE
    # =========================

    def _parse_response(
        self,
        content: str
    ) -> List[NodeScore]:

        parsed = json.loads(content)

        scores = []

        for item in parsed:

            score = NodeScore(
                node_id=item["node_id"],
                score=float(item["score"]),
                reason=item.get(
                    "reason",
                    ""
                )
            )

            scores.append(score)

        return scores