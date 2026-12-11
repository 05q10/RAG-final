# phase4/verifier.py

import json
import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from dotenv import load_dotenv
from models.groq import call_llama, call_llama_vision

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
            # Safegaurd: Cap to the last 2 images to stay under the 3-image limit
            # AND the 7000 ITPM token limit (since each image is ~2800 tokens).
            if len(image_paths) > 2:
                image_paths = image_paths[-2:]

            for path in image_paths:
                if not os.path.exists(path):
                    raise FileNotFoundError(
                        f"Missing image: {path}"
                    )

            content = call_llama_vision(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                image_paths=image_paths
            )
            print(f"RAW VERIFIER OUTPUT:\n{content}\n")

            if isinstance(content, str) and content.startswith("Error: "):
                raise Exception(content[7:])

            return self._parse_response(
                content
            )

        except Exception as e:
            err_str = str(e)
            status = "api_error"
            if "Too many images" in err_str:
                status = "image_limit_exceeded"
            elif "rate_limit_exceeded" in err_str or "tokens per minute" in err_str or "Request too large" in err_str:
                status = "input_too_large"

            return {
                "status": status,
                "useful": False,
                "need_more_context": True,
                "can_answer": False,
                "answerability": 0.0,
                "completeness": 0.0,
                "confidence": 0.0,
                "answer": "",
                "limitations": err_str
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
                    "status": "parse_error",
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
            status = "low_relevance"
        else:
            status = "success"

        return {

            # --- New progressive fields ---

            "status": status,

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

    def verify_batched(self, query, image_paths, max_images_per_call=2):
        """
        Staged/batched verification for >2 page images so no accumulated
        pages are silently dropped under Groq's 2-image-per-request limit.
        """
        if len(image_paths) <= max_images_per_call:
            res = self.verify(query, image_paths)
            res["batches_verified"] = 1
            res["verified_images"] = list(image_paths)
            return res

        batches = [
            image_paths[i:i + max_images_per_call]
            for i in range(0, len(image_paths), max_images_per_call)
        ]
        batch_results = []
        for batch in batches:
            res = self.verify(query, batch)
            batch_results.append((batch, res))

        useful_items = [(b, r) for b, r in batch_results if r.get("useful") and r.get("answer")]
        api_errors = [r for _, r in batch_results if r.get("status") == "api_error"]

        if not useful_items:
            if api_errors and len(api_errors) == len(batch_results):
                out = dict(api_errors[0])
            else:
                out = {
                    "status": "low_relevance",
                    "useful": False,
                    "need_more_context": True,
                    "can_answer": False,
                    "answerability": 0.0,
                    "completeness": 0.0,
                    "confidence": 0.0,
                    "answer": "",
                    "limitations": "No useful evidence found across verified page batches.",
                }
            out["batches_verified"] = len(batches)
            out["verified_images"] = list(image_paths)
            return out

        evidence_notes = "\n".join(
            f"- Pages {[os.path.basename(p) for p in b]} (conf={r.get('confidence', 0.0)}, need_more={r.get('need_more_context', True)}): {r.get('answer', '')} | limitations: {r.get('limitations', '')}"
            for b, r in useful_items
        )
        synth_prompt = f"""Combine the verified page-batch findings below to answer the user query.
Use ONLY facts stated in the batch findings. If the combined findings still cannot answer the question, set need_more_context=true.

User Query: {query}

Verified Batch Findings:
{evidence_notes}

Return valid JSON only:
{{
  "useful": true or false,
  "need_more_context": true or false,
  "answer": "direct combined answer",
  "confidence": number between 0 and 1,
  "limitations": "remaining gap or empty string"
}}"""
        try:
            raw = call_llama(
                system_prompt="You are a strict JSON-only evidence synthesis bot.",
                user_prompt=synth_prompt,
            )
            parsed = self._parse_response(raw)
        except Exception as e:
            best_b, best_r = max(useful_items, key=lambda x: x[1].get("confidence", 0.0))
            parsed = dict(best_r)
            parsed["limitations"] = f"Synthesis fallback ({e})"

        parsed["batches_verified"] = len(batches)
        parsed["verified_images"] = list(image_paths)
        return parsed