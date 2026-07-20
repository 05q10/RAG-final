import sys
import os

# Add project root to path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import json
import argparse
import uuid
import re

from models.groq import call_llama

GEN_PROMPT = """You are creating benchmark questions to test a document QA system.

Below is a set of content nodes from a paper (id, heading, and either the
node's text or its summary). Generate {n} diverse questions that:
- can be answered using ONE OR MORE of these specific nodes
- vary in type: some factual/lookup, some requiring combining 2+ nodes, some comparative
- have a clear, checkable answer (not open-ended opinion questions)

Nodes:
{nodes_block}

Respond with ONLY a JSON array, no other text. Each item:
{{
  "question": "...",
  "expected_answer": "...",
  "expected_node_ids": ["<node id from above>", ...],
  "category": "factual" | "multi-hop" | "comparative" | "table-lookup"
}}
"""


def flatten_tree(node: dict, out: list, max_text_chars: int = 400):
    """Flatten the nested Node tree into a flat list of (id, heading, text/summary)."""
    text = node.get("summary") or node.get("text") or ""
    out.append(
        {
            "id": node["id"],
            "heading": node.get("heading") or node.get("type", ""),
            "text": text[:max_text_chars],
        }
    )
    for child in node.get("children", []):
        flatten_tree(child, out, max_text_chars)
    return out


def chunk(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def clean_json_output(text: str) -> str:
    if not text or not text.strip():
        return "[]"
    match = re.search(r"```json(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    match = re.search(r"```(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def draft_questions_for_nodes(nodes: list, n: int, paper_name: str) -> list:
    nodes_block = "\n".join(f"[{n_['id']}] {n_['heading']}: {n_['text']}" for n_ in nodes)
    prompt = GEN_PROMPT.format(n=n, nodes_block=nodes_block)

    raw = call_llama(
        system_prompt="You are a strict JSON generator.",
        user_prompt=prompt,
        model="llama-3.3-70b-versatile"
    )
    
    cleaned = clean_json_output(raw)
    try:
        drafted = json.loads(cleaned)
        if not isinstance(drafted, list):
            drafted = []
    except Exception as e:
        print(f"Failed to parse LLM output: {e}\nRaw output: {raw}")
        drafted = []
        
    return drafted


def generate(tree_path: str, out_path: str, n: int, nodes_per_batch: int = 20):
    with open(tree_path) as f:
        tree = json.load(f)

    filename_paper = os.path.basename(tree_path).replace(".json", "")
    paper_name = tree.get("paper_name") or tree.get("id")
    if not paper_name or paper_name == "ROOT":
        paper_name = filename_paper
        
    flat_nodes = flatten_tree(tree, [])
    print(f"Flattened {len(flat_nodes)} nodes from {paper_name}")

    all_drafts = []
    per_batch = max(1, n // max(1, len(flat_nodes) // nodes_per_batch or 1))

    for batch in chunk(flat_nodes, nodes_per_batch):
        try:
            drafted = draft_questions_for_nodes(batch, per_batch, paper_name)
        except Exception as e:
            print(f"SKIPPED batch (LLM Error): {e}")
            continue
        
        for d in drafted:
            if not isinstance(d, dict):
                continue
            d["id"] = f"q_{uuid.uuid4().hex[:8]}"
            d["paper_name"] = paper_name
            d["difficulty"] = "unreviewed"
            all_drafts.append(d)
            
        if len(all_drafts) >= n:
            break

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        for d in all_drafts[:n]:
            f.write(json.dumps(d) + "\n")

    print(f"Wrote {min(len(all_drafts), n)} draft questions to {out_path}")
    print("Review each before adding to your real benchmark set --")
    print("check expected_node_ids are correct and expected_answer is precise.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tree", required=True, help="Path to a tree JSON file")
    parser.add_argument("--out", required=True, help="Output .jsonl path for draft questions")
    parser.add_argument("--n", type=int, default=15)
    args = parser.parse_args()

    generate(args.tree, args.out, args.n)
