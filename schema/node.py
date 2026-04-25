import uuid

class Node:
    def __init__(self, node_type, text=None, level=None, paper_name=None):
        self.id = str(uuid.uuid4())

        self.type = node_type   # heading | paragraph | table | table-row | figure
        self.text = text or ""
        self.level = level      # only for headings

        self.parent = None
        self.children = []

        self.page_start = None
        self.page_end = None

        self.summary = None
        self.embedding = None
        self.paper_name = paper_name

    def add_child(self, child):
        child.parent = self
        self.children.append(child)

        # 🔥 propagate page range upward
        if child.page_start is not None:
            if self.page_start is None:
                self.page_start = child.page_start
            else:
                self.page_start = min(self.page_start, child.page_start)

        if child.page_end is not None:
            if self.page_end is None:
                self.page_end = child.page_end
            else:
                self.page_end = max(self.page_end, child.page_end)

    def is_heading(self):
        return self.type == "heading"

    def is_leaf(self):
        return len(self.children) == 0

    def __repr__(self):
        if self.type == "heading":
            return f"{self.text} (L{self.level}) [{self.page_start}-{self.page_end}]"
        return f"{self.type}: {self.text[:40]}"
    
    def update_page_range(self, start, end):
        changed = False

        if start is not None:
            if self.page_start is None or start < self.page_start:
                self.page_start = start
                changed = True

        if end is not None:
            if self.page_end is None or end > self.page_end:
                self.page_end = end
                changed = True

        # 🔥 propagate upward if anything changed
        if changed and self.parent:
            self.parent.update_page_range(self.page_start, self.page_end)

    def to_dict(self):
        return {
            "id": self.id,
            "type": self.type,
            "text": self.text,
            "level": self.level,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "summary": self.summary,
            "embedding": self.embedding.tolist() if self.embedding is not None else None,
            "paper_name": self.paper_name,
            "children": [child.to_dict() for child in self.children]
        }
        