import os, sys, json, time
import fitz  # PyMuPDF

sys.path.append(os.path.abspath("."))
from complete_paper import run_tree_pipeline

PILOT = ["2310.07609v1.pdf"]
SRC = "evaluation_ls/mmlb/documents"
REPORT = "evaluation_ls/ingest_report.json"

report = json.load(open(REPORT)) if os.path.exists(REPORT) else {}

for pdf in PILOT:
    name = pdf[:-4]
    if report.get(name, {}).get("status") == "ok":
        print("skip (done):", name)
        continue

    folder = os.path.join("qasper", name)
    os.makedirs(folder, exist_ok=True)

    doc = fitz.open(os.path.join(SRC, pdf))
    n_pages = len(doc)
    for i, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=100)          # same dpi as your app
        pix.save(os.path.join(folder, f"page-{i}.jpg"))

    t0 = time.time()
    try:
        run_tree_pipeline(folder)
        status, err = "ok", None
    except Exception as e:
        status, err = "failed", repr(e)

    parsed = len([f for f in os.listdir(os.path.join("output", name))
                  if f.startswith("page-") and f.endswith(".json")]) \
             if os.path.exists(os.path.join("output", name)) else 0

    report[name] = {"status": status, "error": err, "pages": n_pages,
                    "pages_parsed": parsed, "seconds": round(time.time() - t0, 1)}
    json.dump(report, open(REPORT, "w"), indent=2)
    print(name, report[name])