import os, sys, json, time
import fitz  # PyMuPDF

sys.path.append(os.path.abspath("."))
from complete_paper import run_tree_pipeline

PILOT = [
    "2310.07609v1.pdf",                       # 10 pp, 8 qs (re-ingest at temperature 0)
    "2303.05039v2.pdf",                       # 9 pp,  8 qs
    "0e94b4197b10096b1f4c699701570fbf.pdf",   # 15 pp, 7 qs
    "7c3f6204b3241f142f0f8eb8e1fefe7a.pdf",   # 15 pp, 6 qs
    "936c0e2c2e6c8e0c07c51bfaf7fd0a83.pdf",   # 15 pp, 7 qs
    "a5879805d70c854ea4361e43a84e3bb2.pdf",   # 15 pp, 10 qs
    "05-03-18-political-release.pdf",         # 17 pp, 12 qs
    "BRO-GL-MMONEY.pdf",                      # 16 pp, 6 qs
    "3276a5b991c49cf5f9a4af0f7d6fce67.pdf",   # 16 pp, 8 qs
]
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