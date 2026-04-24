from schema.node import Node
import os
import json
import re
from models.groq import call_llama


def get_sorted_pages(folder):
    files = [f for f in os.listdir(folder) if f.startswith("page-") and f.endswith(".json")]

    def extract_num(f):
        return int(re.search(r'page-(\d+)', f).group(1))

    return sorted(files, key=extract_num)

def fix_page_ranges(node):
    if node.is_leaf():
        return node.page_start, node.page_end

    min_page = None
    max_page = None

    for child in node.children:
        c_start, c_end = fix_page_ranges(child)

        if c_start is not None:
            if min_page is None or c_start < min_page:
                min_page = c_start

        if c_end is not None:
            if max_page is None or c_end > max_page:
                max_page = c_end

    node.page_start = min_page
    node.page_end = max_page

    return node.page_start, node.page_end


def build_tree_from_pages(folder):
    # ✅ FIX 1: correct root node
    root = Node("heading", text="ROOT", level=0)

    stack = [root]
    current_node = root

    files = get_sorted_pages(folder)

    for file in files:
        page_number = int(re.search(r'page-(\d+)', file).group(1))

        with open(os.path.join(folder, file), "r", encoding="utf-8") as f:
            data = json.load(f)

        blocks = data.get("blocks", [])

        for i, block in enumerate(blocks):
            btype = block.get("type")

            # ------------------------
            # HANDLE HEADINGS
            # ------------------------
            if btype == "heading":
                title = block.get("text", "").strip()
                level = block.get("level")

                # safety check
                if not isinstance(level, int):
                    print("\n🚨 INVALID HEADING LEVEL DETECTED")
                    print(f"File        : {file}")
                    print(f"Page        : {page_number}")
                    print(f"Block index : {i}")
                    print(f"Title       : {title}")
                    print(f"Block       : {block}\n")

                    level = stack[-1].level + 1  # fallback

                # ✅ FIX 2: correct Node constructor
                node = Node("heading", text=title, level=level)
                node.update_page_range(page_number, page_number)

                # move up stack to correct parent
                while stack and stack[-1].level >= level:
                    stack.pop()

                parent = stack[-1]
                parent.add_child(node)


                stack.append(node)
                current_node = node

            # ------------------------
            # HANDLE CONTENT
            # ------------------------
            elif btype in ["paragraph", "figure", "table", "table-row"]:
                text = block.get("text", "").strip()
                if not text:
                    continue

                if current_node is None:
                    current_node = stack[-1]

                # ✅ FIX 3: create content node instead of add_content
                content_node = Node(
                    node_type=btype,
                    text=text
                )

                content_node.update_page_range(page_number, page_number)

                current_node.add_child(content_node)    

    return root

def node_to_html(node):

    def esc(text):
        return (text or "").replace("<", "&lt;").replace(">", "&gt;")

    label = esc(node.text[:120])

    # ✅ Summary block
    summary_html = f"""
    <div class="summary">
        <b>Summary:</b><br>{esc(node.summary)}
    </div>
    """ if node.summary else ""

    # ✅ Embedding block (safe display)
    embedding_html = f"""
    <div class="embedding">
        <b>Embedding:</b> [{len(node.embedding)} dims]
    </div>
    """ if node.embedding is not None else ""

    html = f"""
    <li>
        <div class="node-card {node.type}">
            <div class="node-header" onclick="toggle(this)">
                <span class="node-type">{node.type.upper()}</span>
                <span class="node-title">{label}</span>
            </div>

            <div class="node-body">
                <div><b>ID:</b> {node.id}</div>
                <div><b>Level:</b> {node.level}</div>
                <div><b>Pages:</b> {node.page_start} → {node.page_end}</div>
                <div><b>Children:</b> {len(node.children)}</div>
                <div><b>Parent:</b> {node.parent.id if node.parent else None}</div>

                {summary_html}
                {embedding_html}

                <div class="full-text">
                    <b>Full Text:</b><br>{esc(node.text)}
                </div>
            </div>
    """

    if node.children:
        html += "<ul class='children'>"
        for child in node.children:
            html += node_to_html(child)
        html += "</ul>"

    html += "</div></li>"
    return html


def generate_html(root):
    tree_html = node_to_html(root)

    return f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>Document Debug Tree</title>

<style>
body {{
    font-family: Arial, sans-serif;
    background: #0f172a;
    color: #e2e8f0;
    padding: 20px;
}}

h2 {{
    margin-bottom: 20px;
}}

ul {{
    list-style: none;
    padding-left: 20px;
    border-left: 1px dashed #334155;
}}

.node-card {{
    background: #1e293b;
    margin: 8px 0;
    border-radius: 8px;
    padding: 10px;
    border: 1px solid #334155;
}}

.node-header {{
    cursor: pointer;
    display: flex;
    gap: 10px;
    font-weight: bold;
}}

.node-title {{
    color: #e2e8f0;
}}

.node-body {{
    margin-top: 8px;
    font-size: 13px;
    color: #cbd5f5;
}}

.full-text {{
    margin-top: 8px;
    background: #020617;
    padding: 8px;
    border-radius: 4px;
    font-family: monospace;
    white-space: pre-wrap;
}}

.summary {{
    margin-top: 8px;
    background: #052e16;
    padding: 8px;
    border-radius: 6px;
    color: #bbf7d0;
}}

.embedding {{
    margin-top: 6px;
    font-size: 12px;
    color: #94a3b8;
    font-style: italic;
}}

/* TYPE COLORS */
.heading {{ border-left: 4px solid #38bdf8; }}
.paragraph {{ border-left: 4px solid #a78bfa; }}
.table {{ border-left: 4px solid #facc15; }}
.table-row {{ border-left: 4px solid #4ade80; }}
.figure {{ border-left: 4px solid #f472b6; }}

.node-type {{
    font-size: 11px;
    opacity: 0.7;
}}

.children {{
    margin-top: 8px;
}}

</style>

<script>
function toggle(el) {{
    const body = el.nextElementSibling;
    const children = el.parentElement.querySelector(".children");

    if (body) {{
        body.style.display = body.style.display === "none" ? "block" : "none";
    }}

    if (children) {{
        children.style.display = children.style.display === "none" ? "block" : "none";
    }}
}}
</script>

</head>

<body>

<h2>📄 Document Structure Debug View</h2>

<ul>
{tree_html}
</ul>

</body>
</html>
"""


# 🔥 PROMPTS

LEAF_SYSTEM_PROMPT = """
You are generating a semantic summary for retrieval.

Summarize the text in 2-3 sentences focusing on:
- main topics discussed
- key concepts and terms
- purpose of the content

Rules:
- Preserve important keywords and domain terms
- Do NOT include unnecessary details or numbers unless essential
- Do NOT add new information
- Make the summary useful for matching against search queries
- Output ONLY the summary text
- Do NOT include prefixes or explanations
"""

PARENT_SYSTEM_PROMPT = """
You are merging multiple section summaries for retrieval.

Task:
- Combine them into a single coherent summary (2-4 sentences)
- Cover ALL distinct topics present in the input
- Preserve important keywords and concepts
- Remove redundancy only

Goal:
The summary should help decide whether this section is relevant to a query.

Rules:
- Do NOT lose important concepts
- Do NOT introduce new information
- Keep it concise but semantically rich
- Output ONLY the final summary text
- Do NOT include prefixes like "Summary:" or explanations
"""


# 🔥 RECURSIVE SUMMARIZATION

def clean_output(text):
    prefixes = ["Here’s a summary:", "Here is a summary:", "Summary:"]
    text = text.strip()
    for p in prefixes:
        if text.startswith(p):
            text = text[len(p):].strip()
    return text

def merge_summaries_in_batches(summaries, system_prompt, max_batch_size=20):
    """
    Recursively merge summaries in batches to avoid context overflow
    """

    if len(summaries) <= max_batch_size:
        combined_input = "\n\n".join(summaries)
        return clean_output(call_llama(system_prompt, combined_input))

    # Step 1: batch
    batched = []
    for i in range(0, len(summaries), max_batch_size):
        chunk = summaries[i:i + max_batch_size]
        combined_input = "\n\n".join(chunk)

        summary = clean_output(call_llama(system_prompt, combined_input))
        batched.append(summary)

    # Step 2: recursively merge
    return merge_summaries_in_batches(batched, system_prompt, max_batch_size)


def summarize_node(node, depth=0):
    indent = "  " * depth

    print(f"{indent}→ {node.type.upper()} (children={len(node.children)})")

    # ✅ Avoid recomputation
    if node.summary is not None:
        print(f"{indent}  [cached]")
        return node.summary

    # 1. Leaf node
    if node.is_leaf():
        print(f"{indent}  [leaf] summarizing")

        if node.text.strip():
            response = call_llama(
                LEAF_SYSTEM_PROMPT,
                node.text
            )
            node.summary = clean_output(response)
        else:
            node.summary = ""

        return node.summary

    # 2. Internal node
    child_summaries = []

    for child in node.children:
        child_summary = summarize_node(child, depth + 1)
        if child_summary:
            child_summaries.append(child_summary)

    if not child_summaries and not node.text.strip():
        node.summary = ""
        return node.summary

    parts = []

    # 🔥 Include node's own text
    if node.text.strip():
        parts.append(f"Section Context:\n{node.text}")

    # 🔥 Include children summaries with structure
    for child in node.children:
        if child.summary:
            label = child.text if child.is_heading() else child.type.upper()
            parts.append(f"{label}:\n{child.summary}")

    # ✅ FIX: actually create input
    valid_summaries = [
    child.summary
    for child in node.children
    if child.summary and child.summary != "Reference"
]

# Include node text as one summary chunk (optional)
    if node.text.strip():
        valid_summaries.insert(0, node.text)

    print(f"{indent}  [parent] merging {len(valid_summaries)} items (batched)")

    node.summary = merge_summaries_in_batches(
        valid_summaries,
        PARENT_SYSTEM_PROMPT,
        max_batch_size=10
    )


    return node.summary


def process_tree(input_folder):
    root = build_tree_from_pages(input_folder)
    fix_page_ranges(root)

    summarize_node(root)

    html = generate_html(root)

    folder_name = os.path.basename(os.path.normpath(input_folder))
    if not folder_name:
        folder_name = "default_tree"
    # Save HTML
    os.makedirs("tree_views", exist_ok=True)
    html_path = os.path.join("tree_views", f"{folder_name}.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    # Save JSON using Node.to_dict()
    os.makedirs("trees", exist_ok=True)
    json_path = os.path.join("trees", f"{folder_name}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(root.to_dict(), f, indent=2, ensure_ascii=False)
        
    print(f"Saved HTML tree to {html_path}")
    print(f"Saved JSON tree to {json_path}")

    
