from schema.node import Node

def from_dict(data):
    node = Node(
        node_type=data["type"],
        text=data["text"],
        level=data["level"],
        paper_name=data.get("paper_name")
    )

    node.id = data["id"]
    node.page_start = data["page_start"]
    node.page_end = data["page_end"]
    node.summary = data["summary"]

    # embeddings
    if data["embedding"] is not None:
        import numpy as np
        node.embedding = np.array(data["embedding"])

    # children
    for child_data in data["children"]:
        child_node = from_dict(child_data)
        node.add_child(child_node)

    return node

def load_tree(filepath):
    import json

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    return from_dict(data)

