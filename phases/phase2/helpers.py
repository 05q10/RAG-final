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
    root = Node("heading", text="ROOT", level=0)

    stack = [root]
    current_node = root

    files = get_sorted_pages(folder)

    for file in files:
        page_number = int(re.search(r'page-(\d+)', file).group(1))

        with open(os.path.join(folder, file), "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            blocks = data
        elif isinstance(data, dict):
            blocks = data if isinstance(data, list) else data.get("blocks", [])
        else:
            blocks = []

        for i, block in enumerate(blocks):
            if not isinstance(block, dict):
                continue
            btype = block.get("type")

            # ------------------------
            # HANDLE HEADINGS
            # ------------------------
            if btype == "heading":
                title = block.get("text", "").strip()
                level = block.get("level")

                if not isinstance(level, int):
                    print("\n🚨 INVALID HEADING LEVEL DETECTED")
                    print(f"File        : {file}")
                    print(f"Page        : {page_number}")
                    print(f"Block index : {i}")
                    print(f"Title       : {title}")
                    print(f"Block       : {block}\n")

                    level = stack[-1].level + 1  # fallback

                node = Node("heading", text=title, level=level)
                node.update_page_range(page_number, page_number)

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

                content_node = Node(
                    node_type=btype,
                    text=text
                )

                content_node.update_page_range(page_number, page_number)

                current_node.add_child(content_node)

    return root


# ─────────────────────────────────────────────
#  Internal helpers for HTML generation
# ─────────────────────────────────────────────

def _esc(text: str) -> str:
    return (text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _to_dict(node) -> dict:
    """Convert a node object (or plain dict) to a plain dict for JSON serialisation."""
    if isinstance(node, dict):
        raw = node
    else:
        raw = {
            "id":         getattr(node, "id", None),
            "type":       getattr(node, "type", "paragraph"),
            "text":       getattr(node, "text", ""),
            "level":      getattr(node, "level", None),
            "page_start": getattr(node, "page_start", None),
            "page_end":   getattr(node, "page_end", None),
            "summary":    getattr(node, "summary", None),
            "embedding":  (
                list(node.embedding) if hasattr(node, "embedding") and node.embedding is not None else None
            ),
            "paper_name": getattr(node, "paper_name", None),
            "children":   [],
        }

    children_raw = raw.get("children", [])
    if hasattr(node, "children"):
        children_raw = node.children  # prefer live attribute

    raw["children"] = [_to_dict(c) for c in (children_raw or [])]
    return raw


# ─────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────

def node_to_html(node) -> str:
    """
    Kept for API compatibility.
    Returns an empty string — the new visualiser builds everything
    from JSON in the browser, so per-node HTML generation is not used.
    Call generate_html(root) directly instead.
    """
    return ""


def generate_html(root) -> str:
    """
    Generate a self-contained HTML file that renders the document tree
    as an interactive split-panel visualiser.

    Args:
        root: The root node of the document tree.
              Accepts both plain dicts (from json.load) and node objects
              with attributes (id, type, text, level, page_start, page_end,
              summary, embedding, children).

    Returns:
        A fully self-contained HTML string. Write it directly to a .html file.
    """
    tree_dict = _to_dict(root)
    json_str  = json.dumps(tree_dict, ensure_ascii=False)
    doc_name  = _esc((tree_dict.get("text") or "Document Tree")[:60])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Document Tree — {doc_name}</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Fira+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family:'Inter',sans-serif; background:#fff; color:#1a1a1a; font-size:13px; line-height:1.5; }}
.layout {{ display:flex; height:100vh; overflow:hidden; }}

/* ── LEFT ── */
.left {{ width:380px; flex-shrink:0; border-right:1px solid #e5e7eb; display:flex; flex-direction:column; background:#fafafa; }}
.left-header {{ padding:16px 16px 12px; border-bottom:1px solid #e5e7eb; background:#fff; }}
.left-header h1 {{ font-size:14px; font-weight:600; color:#111; letter-spacing:-0.01em; }}
.left-header p {{ font-size:11px; color:#9ca3af; margin-top:2px; }}
.toolbar {{ display:flex; gap:6px; padding:10px 12px; border-bottom:1px solid #e5e7eb; background:#fff; align-items:center; }}
.search {{ flex:1; border:1px solid #e5e7eb; border-radius:6px; padding:5px 10px; font-size:12px; font-family:'Inter',sans-serif; outline:none; color:#111; background:#f9fafb; transition:border-color 0.15s; }}
.search:focus {{ border-color:#6b7280; background:#fff; }}
.search::placeholder {{ color:#c4c9d4; }}
.tbtn {{ padding:5px 10px; border:1px solid #e5e7eb; border-radius:6px; background:#fff; font-size:11px; font-family:'Inter',sans-serif; color:#6b7280; cursor:pointer; white-space:nowrap; transition:all 0.12s; }}
.tbtn:hover {{ border-color:#9ca3af; color:#111; }}
.filters {{ display:flex; gap:5px; padding:8px 12px; border-bottom:1px solid #e5e7eb; background:#fff; flex-wrap:wrap; }}
.fpill {{ display:flex; align-items:center; gap:4px; padding:2px 8px; border-radius:20px; border:1px solid #e5e7eb; font-size:10px; font-weight:500; cursor:pointer; color:#6b7280; transition:opacity 0.12s; user-select:none; }}
.fpill .dot {{ width:6px; height:6px; border-radius:50%; }}
.fpill[data-t="heading"] .dot  {{ background:#3b82f6; }}
.fpill[data-t="paragraph"] .dot {{ background:#8b5cf6; }}
.fpill[data-t="table"] .dot    {{ background:#f59e0b; }}
.fpill[data-t="figure"] .dot   {{ background:#ec4899; }}
.fpill.off {{ opacity:0.3; }}
.tree-scroll {{ flex:1; overflow-y:auto; padding:8px 0; }}
.tree-scroll::-webkit-scrollbar {{ width:4px; }}
.tree-scroll::-webkit-scrollbar-thumb {{ background:#e5e7eb; border-radius:2px; }}

/* ── TREE ROWS ── */
.trow {{ display:flex; align-items:center; padding:0 10px; height:28px; cursor:pointer; transition:background 0.08s; gap:2px; }}
.trow:hover {{ background:#f3f4f6; }}
.trow.active {{ background:#eff6ff !important; }}
.trow.filtered-out {{ display:none; }}
.connectors {{ display:flex; align-items:stretch; height:28px; flex-shrink:0; }}
.conn {{ width:16px; flex-shrink:0; position:relative; }}
.conn.vline::before {{ content:''; position:absolute; left:7px; top:0; bottom:0; width:1px; background:#d1d5db; }}
.conn.elbow::before {{ content:''; position:absolute; left:7px; top:0; bottom:14px; width:1px; background:#d1d5db; }}
.conn.elbow::after  {{ content:''; position:absolute; left:7px; top:14px; width:9px; height:1px; background:#d1d5db; }}
.expander {{ width:16px; height:16px; flex-shrink:0; display:flex; align-items:center; justify-content:center; border-radius:3px; border:1px solid #e5e7eb; background:#fff; font-size:9px; color:#9ca3af; cursor:pointer; margin-right:5px; font-weight:600; line-height:1; transition:all 0.1s; }}
.expander:hover {{ border-color:#9ca3af; color:#374151; }}
.expander.leaf {{ border-color:transparent; background:transparent; color:transparent; cursor:default; }}
.badge {{ font-size:8.5px; font-weight:600; padding:1px 5px; border-radius:3px; margin-right:6px; flex-shrink:0; letter-spacing:0.03em; }}
.b-heading   {{ background:#eff6ff; color:#2563eb; }}
.b-paragraph {{ background:#f5f3ff; color:#7c3aed; }}
.b-table     {{ background:#fffbeb; color:#d97706; }}
.b-figure    {{ background:#fdf2f8; color:#db2777; }}
.trow-label {{ font-size:11.5px; color:#374151; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; flex:1; }}
.trow-label.is-heading {{ font-weight:600; color:#111; }}
.trow-label.is-root    {{ font-weight:700; color:#111; }}
.trow-pg {{ font-size:10px; color:#c4c9d4; flex-shrink:0; margin-left:6px; font-family:'Fira Mono',monospace; }}

/* ── RIGHT ── */
.right {{ flex:1; display:flex; flex-direction:column; overflow:hidden; background:#fff; }}
.breadcrumb {{ padding:10px 20px; border-bottom:1px solid #e5e7eb; display:flex; align-items:center; gap:4px; flex-wrap:wrap; min-height:40px; }}
.bc-item {{ font-size:11px; color:#9ca3af; cursor:pointer; white-space:nowrap; }}
.bc-item:hover {{ color:#374151; }}
.bc-item.cur {{ color:#111; font-weight:500; }}
.bc-sep {{ color:#d1d5db; font-size:11px; }}
.detail {{ flex:1; overflow-y:auto; padding:24px; }}
.detail::-webkit-scrollbar {{ width:4px; }}
.detail::-webkit-scrollbar-thumb {{ background:#e5e7eb; border-radius:2px; }}
.empty {{ display:flex; flex-direction:column; align-items:center; justify-content:center; height:100%; gap:8px; }}
.empty svg {{ width:40px; height:40px; opacity:0.2; }}
.empty p {{ font-size:13px; color:#9ca3af; }}
.empty small {{ font-size:11px; color:#c4c9d4; }}
.card {{ max-width:700px; border:1px solid #e5e7eb; border-radius:10px; overflow:hidden; animation:fadeUp 0.15s ease; }}
@keyframes fadeUp {{ from {{ opacity:0; transform:translateY(6px); }} to {{ opacity:1; transform:translateY(0); }} }}
.card-top {{ padding:18px 20px 14px; border-bottom:1px solid #f3f4f6; position:relative; }}
.card-accent {{ position:absolute; top:0; left:0; right:0; height:3px; border-radius:10px 10px 0 0; }}
.acc-heading   {{ background:#3b82f6; }}
.acc-paragraph {{ background:#8b5cf6; }}
.acc-table     {{ background:#f59e0b; }}
.acc-figure    {{ background:#ec4899; }}
.card-type-row {{ display:flex; align-items:center; gap:8px; margin-bottom:8px; margin-top:4px; }}
.card-type-tag {{ font-size:10px; font-weight:600; padding:2px 8px; border-radius:20px; letter-spacing:0.04em; text-transform:uppercase; }}
.card-id {{ font-size:10px; color:#9ca3af; font-family:'Fira Mono',monospace; }}
.card-title {{ font-size:15px; font-weight:600; color:#111; line-height:1.4; margin-bottom:12px; }}
.meta-row {{ display:flex; gap:8px; flex-wrap:wrap; }}
.meta-pill {{ display:flex; align-items:center; gap:4px; font-size:10.5px; color:#6b7280; background:#f9fafb; border:1px solid #e5e7eb; padding:2px 8px; border-radius:5px; }}
.meta-pill b {{ color:#111; font-weight:500; }}
.meta-pill.clickable {{ cursor:pointer; }}
.meta-pill.clickable:hover {{ border-color:#9ca3af; }}
.card-body {{ padding:16px 20px; display:flex; flex-direction:column; gap:14px; }}
.section-head {{ font-size:10px; font-weight:600; text-transform:uppercase; letter-spacing:0.07em; color:#9ca3af; margin-bottom:7px; display:flex; align-items:center; gap:8px; }}
.section-head::after {{ content:''; flex:1; height:1px; background:#f3f4f6; }}
.summary-box {{ background:#f0fdf4; border:1px solid #bbf7d0; border-radius:6px; padding:12px 14px; font-size:12px; color:#166534; line-height:1.7; }}
.text-box {{ background:#f9fafb; border:1px solid #e5e7eb; border-radius:6px; padding:12px 14px; font-size:12px; color:#374151; line-height:1.75; white-space:pre-wrap; word-break:break-word; font-family:'Fira Mono',monospace; max-height:280px; overflow-y:auto; }}
.text-box::-webkit-scrollbar {{ width:3px; }}
.text-box::-webkit-scrollbar-thumb {{ background:#e5e7eb; }}
.children-list {{ display:flex; flex-direction:column; gap:4px; }}
.child-row {{ display:flex; align-items:center; gap:8px; padding:7px 10px; border:1px solid #e5e7eb; border-radius:6px; cursor:pointer; transition:all 0.1s; background:#fff; }}
.child-row:hover {{ background:#f9fafb; border-color:#d1d5db; }}
.child-label {{ font-size:11.5px; color:#374151; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; flex:1; }}
.child-arrow {{ color:#d1d5db; font-size:13px; }}
.child-pg {{ font-size:10px; color:#c4c9d4; font-family:'Fira Mono',monospace; flex-shrink:0; }}
</style>
</head>
<body>
<div class="layout">
  <div class="left">
    <div class="left-header">
      <h1>Document Tree</h1>
      <p>{doc_name}</p>
    </div>
    <div class="toolbar">
      <input class="search" id="search" placeholder="Search…" autocomplete="off">
      <button class="tbtn" onclick="expandAll()">Expand</button>
      <button class="tbtn" onclick="collapseAll()">Collapse</button>
    </div>
    <div class="filters" id="filters"></div>
    <div class="tree-scroll" id="tree-scroll"></div>
  </div>
  <div class="right">
    <div class="breadcrumb" id="breadcrumb">
      <span style="font-size:11px;color:#d1d5db">Select a node to inspect</span>
    </div>
    <div class="detail" id="detail">
      <div class="empty">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
          <path d="M3 7h18M3 12h18M3 17h10"/>
        </svg>
        <p>No node selected</p>
        <small>Click any node in the tree on the left</small>
      </div>
    </div>
  </div>
</div>
<script>
const TREE={json_str};
const nodeMap={{}},nodeParent={{}};
function index(n,p=null,d=0){{n._depth=d;nodeMap[n.id]=n;nodeParent[n.id]=p;(n.children||[]).forEach(c=>index(c,n,d+1));}}
index(TREE);
const TC={{
  heading:  {{label:'HDG', badge:'b-heading',   dot:'#3b82f6',tag:'#eff6ff',tagc:'#2563eb',acc:'acc-heading'}},
  paragraph:{{label:'PARA',badge:'b-paragraph',dot:'#8b5cf6',tag:'#f5f3ff',tagc:'#7c3aed',acc:'acc-paragraph'}},
  table:    {{label:'TBL', badge:'b-table',     dot:'#f59e0b',tag:'#fffbeb',tagc:'#d97706',acc:'acc-table'}},
  figure:   {{label:'FIG', badge:'b-figure',    dot:'#ec4899',tag:'#fdf2f8',tagc:'#db2777',acc:'acc-figure'}},
}};
function tc(t){{return TC[t]||TC.paragraph;}}
const counts={{}};
Object.values(nodeMap).forEach(n=>counts[n.type]=(counts[n.type]||0)+1);
const hiddenTypes=new Set();
const filtersEl=document.getElementById('filters');
Object.keys(TC).forEach(type=>{{
  if(!counts[type])return;
  const p=document.createElement('div');
  p.className='fpill';p.dataset.t=type;
  p.innerHTML=`<div class="dot"></div>${{type}} <span style="color:#c4c9d4;margin-left:2px">${{counts[type]}}</span>`;
  p.onclick=()=>{{hiddenTypes.has(type)?(hiddenTypes.delete(type),p.classList.remove('off')):(hiddenTypes.add(type),p.classList.add('off'));applyFilter();}};
  filtersEl.appendChild(p);
}});
const expanded=new Set([TREE.id]);
function expandAll(){{Object.keys(nodeMap).forEach(id=>expanded.add(id));renderTree();applyFilter();}}
function collapseAll(){{expanded.clear();expanded.add(TREE.id);renderTree();applyFilter();}}
function renderTree(){{const s=document.getElementById('tree-scroll');s.innerHTML='';walk(TREE,[],s);}}
function walk(node,ancestors,container){{
  const hasKids=(node.children||[]).length>0;
  const row=document.createElement('div');
  row.className='trow';row.dataset.id=node.id;row.dataset.type=node.type;
  const conn=document.createElement('div');conn.className='connectors';
  ancestors.forEach((isLast,i)=>{{
    const seg=document.createElement('div');
    seg.className=i===ancestors.length-1?'conn elbow':(isLast?'conn':'conn vline');
    conn.appendChild(seg);
  }});
  row.appendChild(conn);
  const exp=document.createElement('div');
  exp.className='expander'+(hasKids?'':' leaf');
  exp.textContent=hasKids?(expanded.has(node.id)?'−':'+'):'';
  if(hasKids){{exp.onclick=e=>{{e.stopPropagation();expanded.has(node.id)?expanded.delete(node.id):expanded.add(node.id);renderTree();applyFilter();}};}}
  row.appendChild(exp);
  const cfg=tc(node.type);
  const badge=document.createElement('span');badge.className=`badge ${{cfg.badge}}`;badge.textContent=cfg.label;
  row.appendChild(badge);
  const lbl=document.createElement('span');
  const depth=ancestors.length;
  lbl.className='trow-label'+(depth===0?' is-root':node.type==='heading'?' is-heading':'');
  lbl.textContent=(node.text||'').slice(0,80)||'—';
  row.appendChild(lbl);
  if(node.page_start){{const pg=document.createElement('span');pg.className='trow-pg';pg.textContent=node.page_start===node.page_end?`${{node.page_start}}`:`${{node.page_start}}–${{node.page_end}}`;row.appendChild(pg);}}
  row.onclick=()=>select(node.id);
  container.appendChild(row);
  if(hasKids&&expanded.has(node.id)){{node.children.forEach((c,i)=>walk(c,[...ancestors,i===node.children.length-1],container));}}
}}
let query='';
document.getElementById('search').addEventListener('input',function(){{
  query=this.value.trim().toLowerCase();
  if(query){{Object.values(nodeMap).forEach(n=>{{if((n.text||'').toLowerCase().includes(query)||(n.summary||'').toLowerCase().includes(query)){{let c=nodeParent[n.id];while(c){{expanded.add(c.id);c=nodeParent[c.id];}}}}}});renderTree();}}
  applyFilter();
}});
function applyFilter(){{
  const matchIds=new Set();
  if(query)Object.values(nodeMap).forEach(n=>{{if((n.text||'').toLowerCase().includes(query)||(n.summary||'').toLowerCase().includes(query))matchIds.add(n.id);}});
  document.querySelectorAll('.trow').forEach(row=>{{
    let hide=hiddenTypes.has(row.dataset.type);
    if(!hide&&query&&!matchIds.has(row.dataset.id))hide=true;
    row.classList.toggle('filtered-out',hide);
  }});
}}
function select(id){{
  document.querySelectorAll('.trow.active').forEach(r=>r.classList.remove('active'));
  const row=document.querySelector(`.trow[data-id="${{id}}"]`);
  if(row)row.classList.add('active');
  renderDetail(nodeMap[id]);renderBreadcrumb(nodeMap[id]);
}}
function jumpTo(id){{
  let c=nodeParent[id];while(c){{expanded.add(c.id);c=nodeParent[c.id];}}
  renderTree();applyFilter();select(id);
  const row=document.querySelector(`.trow[data-id="${{id}}"]`);
  if(row)row.scrollIntoView({{block:'center',behavior:'smooth'}});
}}
function renderBreadcrumb(node){{
  const chain=[];let cur=node;while(cur){{chain.unshift(cur);cur=nodeParent[cur.id];}}
  document.getElementById('breadcrumb').innerHTML=chain.map((n,i)=>{{
    const lbl=esc((n.text||n.type).slice(0,28));
    const isCur=i===chain.length-1;
    return `<span class="bc-item${{isCur?' cur':''}}" onclick="jumpTo('${{n.id}}')">${{lbl}}</span>${{isCur?'':'<span class="bc-sep">›</span>'}}`
  }}).join('');
}}
function renderDetail(node){{
  const cfg=tc(node.type);
  const parent=nodeParent[node.id];
  const children=node.children||[];
  const summaryHtml=node.summary?`<div><div class="section-head">Summary</div><div class="summary-box">${{esc(node.summary)}}</div></div>`:'';
  const textHtml=node.text?`<div><div class="section-head">Full Text</div><div class="text-box">${{esc(node.text)}}</div></div>`:'';
  const childrenHtml=children.length?`<div><div class="section-head">Children (${{children.length}})</div><div class="children-list">${{children.map(c=>{{const cc=tc(c.type);const pg=c.page_start?(c.page_start===c.page_end?`p${{c.page_start}}`:`p${{c.page_start}}–${{c.page_end}}`):'';;return `<div class="child-row" onclick="jumpTo('${{c.id}}')"><span class="badge ${{cc.badge}}">${{cc.label}}</span><span class="child-label">${{esc((c.text||'').slice(0,80)||'—')}}</span><span class="child-pg">${{pg}}</span><span class="child-arrow">›</span></div>`;}}).join('')}}</div></div>`:'';
  const parentChip=parent?`<div class="meta-pill clickable" onclick="jumpTo('${{parent.id}}')">Parent <b>${{esc((parent.text||parent.type).slice(0,24))}}</b> ›</div>`:'';
  document.getElementById('detail').innerHTML=`
    <div class="card">
      <div class="card-top">
        <div class="card-accent ${{cfg.acc}}"></div>
        <div class="card-type-row">
          <span class="card-type-tag" style="background:${{cfg.tag}};color:${{cfg.tagc}}">${{node.type.toUpperCase()}}</span>
          <span class="card-id">${{node.id}}</span>
        </div>
        <div class="card-title">${{esc((node.text||'').slice(0,200)||'—')}}</div>
        <div class="meta-row">
          <div class="meta-pill">Level <b>${{node.level??'—'}}</b></div>
          <div class="meta-pill">Pages <b>${{node.page_start??'?'}}–${{node.page_end??'?'}}</b></div>
          <div class="meta-pill">Children <b>${{children.length}}</b></div>
          <div class="meta-pill">Depth <b>${{node._depth}}</b></div>
          ${{node.embedding?`<div class="meta-pill">Embedding <b>${{node.embedding.length}}d</b></div>`:''}}
          ${{parentChip}}
        </div>
      </div>
      <div class="card-body">${{summaryHtml}}${{textHtml}}${{childrenHtml}}</div>
    </div>`;
}}
function esc(s){{return(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');}}
renderTree();
setTimeout(()=>select(TREE.id),30);
</script>
</body>
</html>"""


# 🔥 PROMPTS

LEAF_SYSTEM_PROMPT = """
You are a strict summarization bot. Your ONLY task is to generate a semantic summary for retrieval.

Summarize the text provided inside the <text> tags in 1-3 sentences focusing on:
- main topics discussed
- key concepts and terms
- purpose of the content

CRITICAL RULES:
- NEVER converse with the user.
- NEVER say "I'm ready", "Here is the summary", or "Please provide the text".
- Output ONLY the raw summary text and absolutely nothing else.
- Preserve important keywords and domain terms.
- Do NOT add new information.
"""

PARENT_SYSTEM_PROMPT = """
You are a strict summarization bot. Your ONLY task is to merge multiple section summaries into one.

Task:
- Combine the summaries provided inside the <text> tags into a single coherent summary (2-4 sentences).
- Cover ALL distinct topics present in the input.
- Preserve important keywords and concepts.
- Remove redundancy only.

CRITICAL RULES:
- NEVER converse with the user.
- NEVER say "I'm ready", "Here is the summary", or "Please provide the text".
- Output ONLY the raw combined summary text and absolutely nothing else.
"""


# 🔥 RECURSIVE SUMMARIZATION

def clean_output(text):
    prefixes = ["Here's a summary:", "Here is a summary:", "Summary:"]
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
        return clean_output(call_llama(system_prompt, f"<text>\n{combined_input}\n</text>"))

    # Step 1: batch
    batched = []
    for i in range(0, len(summaries), max_batch_size):
        chunk = summaries[i:i + max_batch_size]
        combined_input = "\n\n".join(chunk)

        summary = clean_output(call_llama(system_prompt, f"<text>\n{combined_input}\n</text>"))
        batched.append(summary)

    # Step 2: recursively merge
    return merge_summaries_in_batches(batched, system_prompt, max_batch_size)


def summarize_node(node, depth=0):
    indent = "  " * depth

    print(f"{indent}→ {node.type.upper()} (children={len(node.children)})")

    # Avoid recomputation
    if node.summary is not None:
        print(f"{indent}  [cached]")
        return node.summary

    # 1. Leaf node
    if node.is_leaf():
        print(f"{indent}  [leaf] summarizing")

        if node.text.strip():
            # If the text is very short, just use it as the summary
            if len(node.text.split()) < 10:
                node.summary = node.text.strip()
            else:
                response = call_llama(
                    LEAF_SYSTEM_PROMPT,
                    f"<text>\n{node.text}\n</text>"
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

    # Include node's own text
    if node.text.strip():
        parts.append(f"Section Context:\n{node.text}")

    # Include children summaries with structure
    for child in node.children:
        if child.summary:
            label = child.text if child.is_heading() else child.type.upper()
            parts.append(f"{label}:\n{child.summary}")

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