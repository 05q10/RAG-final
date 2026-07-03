import re
from models.gemma import call_gemma
import os
import json
import time
from PIL import Image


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


def call_with_retry(system_prompt, user_prompt, image_path):
    compressed_path = compress_image(image_path)

    for attempt in range(3):
        print(f"--- Attempt {attempt + 1} ---")
        raw_output = call_gemma(system_prompt, user_prompt, compressed_path)

        if is_valid_json_output(raw_output):
            if compressed_path != image_path and os.path.exists(compressed_path):
                os.remove(compressed_path)
            return raw_output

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

    print("❌ Failed after retries")
    if compressed_path != image_path and os.path.exists(compressed_path):
        os.remove(compressed_path)
    return None

def process_pages(input_folder, output_folder):

    os.makedirs(output_folder, exist_ok=True)

    pages = sorted(
        [f for f in os.listdir(input_folder) if f.endswith(".jpg")],
        key=lambda x: int(re.search(r"page-(\d+)", x).group(1))
    )

    last_headings = []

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

                # Extract headings from existing JSON
                new_headings = extract_headings(parsed)

                if new_headings:
                    last_headings = new_headings

                print(f"Loaded headings: {last_headings}\n")

            except Exception as e:
                print(f"⚠️ Failed to load existing JSON: {e}")

            continue  # 🚀 skip API call completely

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

        # ---- CALL WITH RETRY ---- #
        raw_output = call_with_retry(SYSTEM_PROMPT, user_prompt, page_path)

        if raw_output is None:
            print(f"Skipping {page} due to repeated failure\n")
            continue

        # ---- Clean JSON ---- #
        cleaned = clean_json_output(raw_output)

        try:
            parsed = json.loads(cleaned)
        except Exception as e:
            print(f"JSON error on {page}: {e}")
            continue

        # ---- Save JSON ---- #
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(parsed, f, indent=2, ensure_ascii=False)

        # ---- Extract headings ---- #
        new_headings = extract_headings(parsed)

        if new_headings:
            last_headings = new_headings

        print(f"Updated headings: {last_headings}\n")

        time.sleep(1)