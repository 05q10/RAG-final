import re
import inspect
from models.groq import call_llama_vision, get_usage_events
import os
import json
import time
from PIL import Image

PHASE1_PROMPT_VERSION = "v1.1-repair"


class QuotaExceededStop(Exception):
    """Raised when token budget or API rate limit is reached so work stops cleanly."""
    pass


def repair_truncated_json(raw_output):
    """
    Recover complete block objects from truncated JSON output of the form
    {"blocks": [ {...}, {...}, <truncated> }.
    Returns parsed dict {"blocks": [...]} or None if nothing salvageable.
    """
    cleaned = clean_json_output(raw_output)
    if not cleaned:
        return None
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and isinstance(parsed.get("blocks"), list):
            return parsed
    except Exception:
        pass

    idx = cleaned.find("[")
    if idx == -1:
        return None

    blocks = []
    in_str = False
    escape = False
    depth = 0
    obj_start = None
    for i in range(idx + 1, len(cleaned)):
        ch = cleaned[i]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            if depth == 0:
                obj_start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and obj_start is not None:
                    snippet = cleaned[obj_start:i + 1]
                    try:
                        obj = json.loads(snippet)
                        if isinstance(obj, dict) and "type" in obj and "text" in obj:
                            blocks.append(obj)
                    except Exception:
                        pass
                    obj_start = None

    if blocks:
        return {"blocks": blocks}
    return None


def clean_json_output(text):
    if not text or not text.strip():
        return None

    # Extract JSON inside ```json ... ```
    match = re.search(r"```json(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Extract JSON inside ``` ... ```
    match = re.search(r"```(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Otherwise return as-is
    return text.strip()

def extract_headings(data):
    headings = []

    # If root is dict → get blocks
    if isinstance(data, dict):
        data = data.get("blocks", [])

    # If still string → try parsing again
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except:
            return []

    # Ensure it's a list
    if not isinstance(data, list):
        return []

    for block in data:
        if isinstance(block, dict) and block.get("type") == "heading":
            headings.append(block)  # ✅ keep FULL object

    return headings


SYSTEM_PROMPT = r"""You are a document layout parser.

Analyze this page carefully and extract ALL content blocks in correct reading order.

You will also be given previously extracted blocks from earlier page(s). Use that context to understand heading hierarchy and numbering patterns.

----------------------------------

LAYOUT HANDLING

- Detect if the page has multiple columns

- If the page has multiple columns:
  - Read LEFT column top to bottom first, then RIGHT column top to bottom
  - Do NOT interleave columns
  - Minor ordering mistakes are acceptable, but column grouping must remain correct
  - If a sentence is split across columns at the same level, merge it

- If the page is single-column:
  - Read top to bottom

----------------------------------

HEADING HIERARCHY & INDEXING (VERY IMPORTANT)

You MUST determine heading hierarchy using:
1. Current page visual structure (font size, spacing, alignment, typography)
2. Previous page extracted blocks (context continuity)

For every heading:
- Assign a hierarchy level:
  - level = 1 (top level)
  - level increases with nesting (2, 3, ...)

- Infer indexing type (DO NOT rely only on explicit numbering):
  - "numeric" → 1, 2, 3, 1.1, etc.
  - "roman" → I, II, III, iv, etc.
  - "alphabetic" → A, B, C or a, b, c
  - "mixed" → combinations like 1.a, i), etc.
  - "none" → no visible indexing

- Use previous page context to:
  - Continue numbering sequences correctly
  - Maintain consistent hierarchy levels
  - Infer missing numbering patterns

- If numbering continues (e.g., I, II → III), preserve continuity

- If no explicit numbering is present:
  - Infer hierarchy purely from formatting and typography

----------------------------------

HEADING DETECTION RULES

A heading is:
- Larger font OR
- Distinct spacing OR
- Structural separation OR
- Numbered / lettered pattern

ALSO treat as headings:
- Numbered/lettered items (1), 2), a), b), i), etc.)
- Short phrases introducing a concept followed by explanation

IMPORTANT:
- Subsections MUST ALWAYS be separate heading blocks
- If a heading introduces a concept and is followed by explanation:
  - Split into:
    - One heading block
    - Followed by paragraph block(s)

- NEVER merge headings with paragraphs

----------------------------------

TEXT BLOCK RULES

- Preserve exact text
- Do NOT merge unrelated blocks
- Maintain logical reading order

----------------------------------

TABLE HANDLING

If a table is present:
- Include any associated title/caption (e.g., "TABLE I", "Summary of ...") as part of the table context
- DO NOT create separate heading or paragraph blocks for table titles or captions

- Create EXACTLY ONE block:
  - type = "table"
  - text = a natural language summary describing what kind of data the table contains

----------------------------------

FIGURE HANDLING

If a figure is present:
- type = "figure"
- Include:
  - Caption/title (if present)
  - Short factual summary of what is visible

----------------------------------

OUTPUT FORMAT (STRICT JSON ONLY)

{
  "blocks": [
    {
      "type": "heading | paragraph | figure | table",
      "text": "...",
      "level": integer (ONLY for headings, else null),
      "indexing_type": "numeric | roman | alphabetic | mixed | none" (ONLY for headings, else null)
    }
  ]
}

----------------------------------

STRICT RULES

1. COVER FULL PAGE
- Include ALL content (all columns if present)
- Do NOT skip anything

2. NO HALLUCINATION
- Only extract visible content

3. COMPLETENESS
- Do NOT truncate output
- Ensure valid JSON
- Ensure all brackets are closed

4. OUTPUT
- ONLY JSON
- No explanations
- No markdown

5. OUTPUT SANITIZATION
- Output MUST be valid JSON (strictly parsable)
- Do NOT include control characters (no tabs, newlines inside text)
- Replace unusual or broken characters (e.g., ª, �) with clean text or remove them
- NEVER generate Unicode escape sequences (e.g., \uXXXX)
- NEVER output a backslash (\) unless it is properly escaped as \\
- If any text contains backslashes or encoded sequences, remove or simplify them
- Normalize dashes and spacing (use standard characters only)

----------------------------------

FINAL REQUIREMENT

Return COMPLETE and VALID JSON ending with }"""


# ------------------ IMAGE COMPRESS ------------------ #
def compress_image(path):
    try:
        img = Image.open(path)
        img.thumbnail((768, 768))  # reduce size even more
        temp_path = f"temp_compressed_{os.path.basename(path)}.jpg"
        img.save(temp_path, quality=50)
        return temp_path
    except Exception as e:
        print(f"Compression failed: {e}")
        return path


def is_valid_json_output(raw_output):
    if not raw_output or "<!DOCTYPE html>" in raw_output:
        return False
    try:
        cleaned = clean_json_output(raw_output)
        if not cleaned:
            return False
        json.loads(cleaned)
        return True
    except Exception:
        return False


def is_524_error(output):
    return "524" in str(output) and "timeout" in str(output).lower()


def is_rate_limit_error(err_or_output):
    s = str(err_or_output).lower()
    return "429" in s or "rate_limit_exceeded" in s or "tokens per day" in s or "tpd" in s


def call_with_retry(system_prompt, user_prompt, image_path):
    compressed_path = compress_image(image_path)
    last_raw = None
    last_err = None
    ev_start = len(get_usage_events())

    try:
        for attempt in range(3):
            print(f"--- Attempt {attempt + 1} ---")
            try:
                raw_output = call_llama_vision(SYSTEM_PROMPT, user_prompt,
[compressed_path], max_tokens=1000)
            except Exception as e:
                last_err = str(e)
                if is_rate_limit_error(e):
                    raise QuotaExceededStop(str(e))
                print(f"⚠️ API error: {e} → retrying in 5s...")
                time.sleep(5)
                continue

            last_raw = raw_output
            if is_rate_limit_error(raw_output):
                raise QuotaExceededStop(str(raw_output))

            if is_valid_json_output(raw_output):
                parsed = json.loads(clean_json_output(raw_output))
                events = get_usage_events()[ev_start:]
                return parsed, {
                    "status": "parsed",
                    "attempts": attempt + 1,
                    "repaired": False,
                    "prompt_tokens": sum(e["prompt_tokens"] for e in events),
                    "completion_tokens": sum(e["completion_tokens"] for e in events),
                    "total_tokens": sum(e["total_tokens"] for e in events),
                    "error": None,
                }

            print(raw_output)
            if is_524_error(raw_output):
                print(f"⏳ 524 timeout → waiting {30 * (attempt + 1)}s before retry...")
                time.sleep(30 * (attempt + 1))
            elif "-1" in str(raw_output) or "Internal Server Error" in str(raw_output):
                print(f"⚠️ Internal Server Error → waiting {10 * (attempt + 1)}s before retry...")
                time.sleep(10 * (attempt + 1))
            else:
                print("⚠️ JSON error → retrying in 5s...")
                time.sleep(5)

        # Attempt truncated JSON repair before giving up
        if last_raw:
            repaired = repair_truncated_json(last_raw)
            if repaired is not None:
                print(f"🩹 Repaired truncated JSON ({len(repaired.get('blocks', []))} blocks recovered)")
                events = get_usage_events()[ev_start:]
                return repaired, {
                    "status": "repaired",
                    "attempts": 3,
                    "repaired": True,
                    "prompt_tokens": sum(e["prompt_tokens"] for e in events),
                    "completion_tokens": sum(e["completion_tokens"] for e in events),
                    "total_tokens": sum(e["total_tokens"] for e in events),
                    "error": "truncated_json_repaired",
                }

        print("❌ Failed after retries")
        events = get_usage_events()[ev_start:]
        return None, {
            "status": "failed",
            "attempts": 3,
            "repaired": False,
            "prompt_tokens": sum(e["prompt_tokens"] for e in events),
            "completion_tokens": sum(e["completion_tokens"] for e in events),
            "total_tokens": sum(e["total_tokens"] for e in events),
            "error": last_err or "invalid_json_after_retries",
        }
    finally:
        if compressed_path != image_path and os.path.exists(compressed_path):
            os.remove(compressed_path)


def _load_manifest(manifest_path):
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return None


def _save_manifest(manifest_path, manifest):
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def process_pages(input_folder, output_folder, cache_key=None, quota_budget=None, est_tokens_per_page=3500):
    os.makedirs(output_folder, exist_ok=True)
    vision_model = inspect.signature(call_llama_vision).parameters["model"].default
    manifest_path = os.path.join(output_folder, "phase1_manifest.json")

    pages = sorted(
        [f for f in os.listdir(input_folder) if f.endswith(".jpg")],
        key=lambda x: int(re.search(r"page-(\d+)", x).group(1))
    )

    manifest = _load_manifest(manifest_path)
    if manifest is None or (cache_key and manifest.get("cache_key") != cache_key):
        manifest = {
            "cache_key": cache_key,
            "vision_model": vision_model,
            "prompt_version": PHASE1_PROMPT_VERSION,
            "total_pages": len(pages),
            "tokens_used_in_doc": 0,
            "quota_stopped": False,
            "pages": {},
        }
        _save_manifest(manifest_path, manifest)

    last_headings = []
    session_vision_tokens = 0

    for page in pages:
        page_path = os.path.join(input_folder, page)
        page_num = re.search(r"page-(\d+)", page).group(1)
        output_path = os.path.join(output_folder, f"page-{page_num}.json")

        print(f"Processing {page}...")

        # ------------------ ✅ SKIP IF EXISTS ------------------ #
        if os.path.exists(output_path):
            print("⏩ JSON already exists → skipping API call")
            try:
                with open(output_path, "r", encoding="utf-8") as f:
                    parsed = json.load(f)
                new_headings = extract_headings(parsed)
                if new_headings:
                    last_headings = new_headings
                if page_num not in manifest["pages"]:
                    manifest["pages"][page_num] = {
                        "status": "parsed_cached",
                        "attempts": 0,
                        "repaired": False,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "error": None,
                    }
                    _save_manifest(manifest_path, manifest)
            except Exception as e:
                print(f"⚠️ Failed to load existing JSON: {e}")
            continue

        # ------------------ QUOTA CHECK ------------------ #
        if quota_budget is not None and (session_vision_tokens + est_tokens_per_page > quota_budget):
            manifest["quota_stopped"] = True
            manifest["pages"][page_num] = {
                "status": "quota_stopped",
                "attempts": 0,
                "repaired": False,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "error": f"Stopped cleanly before exceeding budget ({session_vision_tokens}/{quota_budget})",
            }
            _save_manifest(manifest_path, manifest)
            raise QuotaExceededStop(f"Quota budget reached cleanly at {page} ({session_vision_tokens}/{quota_budget} tokens)")

        # ------------------ NORMAL FLOW ------------------ #
        prev_context = (
            "None"
            if not last_headings
            else json.dumps(last_headings, indent=2, ensure_ascii=False)
        )

        user_prompt = f"""
    Previous context for headings:
    {prev_context}

    Analyze this page and extract structured blocks in JSON.
    """

        try:
            parsed, meta = call_with_retry(SYSTEM_PROMPT, user_prompt, page_path)
        except QuotaExceededStop as qerr:
            manifest["quota_stopped"] = True
            manifest["pages"][page_num] = {
                "status": "quota_stopped",
                "attempts": 1,
                "repaired": False,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "error": str(qerr),
            }
            _save_manifest(manifest_path, manifest)
            raise

        session_vision_tokens += meta.get("total_tokens", 0)
        manifest["tokens_used_in_doc"] = manifest.get("tokens_used_in_doc", 0) + meta.get("total_tokens", 0)
        manifest["pages"][page_num] = meta

        if parsed is None:
            _save_manifest(manifest_path, manifest)
            print(f"Skipping {page} due to repeated failure\n")
            continue

        # ---- Save JSON immediately ---- #
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(parsed, f, indent=2, ensure_ascii=False)
        _save_manifest(manifest_path, manifest)

        new_headings = extract_headings(parsed)
        if new_headings:
            last_headings = new_headings

        print(f"Updated headings: {last_headings}\n")
        time.sleep(60)

    manifest["quota_stopped"] = False
    _save_manifest(manifest_path, manifest)