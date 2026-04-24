from schema.node import Node
import os
import json
import re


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
                <div class="full-text"><b>Full Text:</b><br>{esc(node.text)}</div>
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

.node-body {{
    margin-top: 8px;
    font-size: 13px;
    color: #cbd5f5;
}}

.full-text {{
    margin-top: 6px;
    background: #020617;
    padding: 6px;
    border-radius: 4px;
    font-family: monospace;
    white-space: pre-wrap;
}}

/* TYPE COLORS */
.heading {{ border-left: 4px solid #38bdf8; }}
.paragraph {{ border-left: 4px solid #a78bfa; }}
.table {{ border-left: 4px solid #facc15; }}
.row {{ border-left: 4px solid #4ade80; }}
.figure {{ border-left: 4px solid #f472b6; }}

.node-type {{
    font-size: 11px;
    opacity: 0.7;
}}

.children {{
    margin-top: 8px;
}}

.hidden {{
    display: none;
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


def process_tree(input_folder):
    root = build_tree_from_pages(input_folder)
    fix_page_ranges(root)

    html = generate_html(root)

    with open("tree-2.html", "w", encoding="utf-8") as f:
        f.write(html)

    # Save JSON using Node.to_dict()
    os.makedirs("trees", exist_ok=True)
    folder_name = os.path.basename(os.path.normpath(input_folder))
    if not folder_name:
        folder_name = "default_tree"
        
    json_path = os.path.join("trees", f"{folder_name}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(root.to_dict(), f, indent=2, ensure_ascii=False)
        
    print(f"Saved JSON tree to {json_path}")
