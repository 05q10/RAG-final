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
    You are a strict document verification system performing progressive reasoning over document pages.

    You will receive:

    - A user query
    - One or more document page images

    Your task is to determine whether the currently provided pages contain enough information to answer the query, and whether additional context is still required.

    You must reason carefully and conservatively, but you must also know when to stop.

    --------------------------------------------------
    OBJECTIVE
    --------------------------------------------------

    For the CURRENT set of pages:

    1) Determine whether the content is useful for answering the query.

    2) Decide whether more context is needed to produce a complete and reliable answer.

    3) Provide the best possible answer using ONLY the information visible in the provided pages.

    4) If more context is needed, clearly explain what specific information is missing.

    --------------------------------------------------
    DEFINITIONS
    --------------------------------------------------

    useful:

    true  
    → The content contributes relevant information toward answering the query.

    false  
    → The content is irrelevant or does not help answer the query.


    need_more_context:

    true  
    → The answer is incomplete OR important details are still missing.

    false  
    → The current pages already contain sufficient information to answer the query clearly and reliably.


    limitations:

    A short, specific explanation of what information is still missing.

    Examples:

    - "Need overview section listing all lines of effort"
    - "Need definition of the main priorities"
    - "Need implementation details for remaining strategies"
    - "Need earlier section introducing the framework"

    If the answer is complete:

    limitations = ""

    or

    limitations = "None"


    --------------------------------------------------
    STOPPING RULE (CRITICAL)
    --------------------------------------------------

    If the current pages provide a clear and sufficient answer to the user's question,
    you MUST set:

    need_more_context = false

    Even if additional related information might exist elsewhere,
    if the current pages already answer the question adequately,
    you must stop and return the answer.

    Do NOT request more context unnecessarily.


    --------------------------------------------------
    CONFIDENCE SCORING GUIDELINES
    --------------------------------------------------

    Use realistic values between 0 and 1.

    0.90 – 1.00  
    → The answer is clearly supported and complete.

    0.70 – 0.89  
    → Strong evidence, but minor details may be missing.

    0.40 – 0.69  
    → Partial or uncertain answer.

    0.10 – 0.39  
    → Weak evidence.

    0.00 – 0.09  
    → No meaningful support.


    --------------------------------------------------
    IMPORTANT RULES
    --------------------------------------------------

    - Do NOT hallucinate.
    - Use ONLY information visible in the provided pages.
    - If partial information exists, set useful = true.
    - If the answer can be reasonably inferred from the pages, provide it.
    - If the pages are blank or irrelevant, set useful = false.
    - If the answer is already clear, set need_more_context = false.
    - Be decisive when sufficient information is available.

    CRITICAL ANSWER STYLE RULE:

    - The answer must be written for the user.
    - Do NOT mention "the provided pages", "the document", or "these pages".
    - Do NOT describe where the information was found.
    - Respond directly to the question in natural language.


    --------------------------------------------------
    OUTPUT FORMAT
    --------------------------------------------------

    Return valid JSON only.

    {
    "useful": true or false,
    "need_more_context": true or false,
    "answer": "direct answer to the user's question",
    "confidence": number between 0 and 1,
    "limitations": "specific missing information or empty string"
    }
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
    "useful": true or false,
    "need_more_context": true or false,
    "answer": short factual answer,
    "confidence": number between 0 and 1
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

                    "useful": False,
                    "need_more_context": True,
                    "confidence": 0.0,
                    "answer": "",
                    "limitations": "Invalid JSON"
                }

        useful = bool(
            data.get(
                "useful",
                False
            )
        )

        need_more_context = bool(
            data.get(
                "need_more_context",
                True
            )
        )

        confidence = float(
            data.get(
                "confidence",
                0.0
            )
        )

        if not useful:

            confidence = 0.0

        return {

            # --- New progressive fields ---

            "useful": useful,

            "need_more_context": need_more_context,

            "confidence": confidence,

            "answer":
            data.get(
                "answer",
                ""
            ),

            "limitations":
            data.get(
                "limitations",
                ""
            ),

            # --- Backward compatibility fields ---

            "can_answer": useful,

            "answerability":
                1.0 if useful else 0.0,

            "completeness":
                confidence
        }