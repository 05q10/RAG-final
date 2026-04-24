# phase4/verifier.py

import json
import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from dotenv import load_dotenv
from models.gemma import call_gemma_multi_image

load_dotenv()


class Verifier:

    """
    Phase-4 verification engine.

    Determines:

    - can_answer
    - answerability
    - completeness
    - answer
    - limitations
    """

    def __init__(self):

        pass

    # =========================
    # MAIN VERIFY FUNCTION
    # =========================

    def verify(
        self,
        query,
        image_paths
    ):

        system_prompt = self._system_prompt()

        user_prompt = self._user_prompt(
            query
        )

        try:

            for path in image_paths:
                if not os.path.exists(path):
                    raise FileNotFoundError(
                        f"Missing image: {path}"
                    )

            content = call_gemma_multi_image(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                image_paths=image_paths,
                temperature=0
            )

            if isinstance(content, str) and content.startswith("Error: "):
                raise Exception(content[7:])

            return self._parse_response(
                content
            )

        except Exception as e:

            return {

                "can_answer": False,

                "answerability": 0.0,

                "completeness": 0.0,

                "confidence": 0.0,

                "answer": "",

                "limitations": str(e)
            }

    # =========================

    def _system_prompt(self):

        return """
You are a strict document verification system.

Your job is to determine whether the provided page images
contain enough information to answer the query.

Evaluate TWO things:

Answerability:
Can the question be answered from the page?

Completeness:
How complete is the answer?

Confidence rubric  (range for reference - you can use your judgment within the range):

Answerability:

1.0 → clearly answerable
0.8 → strong evidence
0.6 → partially answerable
0.2 → weak evidence
0.0 → not answerable

Completeness:

1.0 → fully explained
0.7 → mostly complete
0.5 → partial
0.3 → minimal
0.0 → none

Rules:

Do not hallucinate.
If the answer exists but is incomplete,
still set can_answer = true.

Return JSON only.
"""

    # =========================

    def _user_prompt(
        self,
        query
    ):

        return f"""
User Query:

{query}

Return JSON:

{{
  "can_answer": true or false,
  "answerability": number between 0 and 1,
  "completeness": number between 0 and 1,
  "answer": short factual answer,
  "limitations": what information is missing
}}
"""

    # =========================

    def _parse_response(
        self,
        content
    ):

        try:

            data = json.loads(
                content
            )

        except Exception:

            try:

                start = content.find("{")

                end = content.rfind("}")

                data = json.loads(
                    content[start:end + 1]
                )

            except Exception:

                return {

                    "can_answer": False,
                    "answerability": 0.0,
                    "completeness": 0.0,
                    "confidence": 0.0,
                    "answer": "",
                    "limitations":
                    "Invalid JSON"
                }

        answerability = float(
            data.get(
                "answerability",
                0.0
            )
        )

        completeness = float(
            data.get(
                "completeness",
                0.0
            )
        )

        confidence = round(
            (
                answerability * 0.7
                +
                completeness * 0.3
            ),
            3
        )

        return {

            "can_answer":
            bool(
                data.get(
                    "can_answer",
                    False
                )
            ),

            "answerability":
            answerability,

            "completeness":
            completeness,

            "confidence":
            confidence,

            "answer":
            data.get(
                "answer",
                ""
            ),

            "limitations":
            data.get(
                "limitations",
                ""
            )
        }