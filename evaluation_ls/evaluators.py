import re


def _norm(s):
    return re.sub(r"\s+", " ", str(s).lower().strip().rstrip("."))


def _num(s):
    s = str(s).strip().rstrip(".")
    m = re.fullmatch(r"-?\d+(?:,\d{3})*(?:\.\d+)?", s)
    return float(m.group().replace(",", "")) if m else None


def _is_abstain(s):
    s = _norm(s)
    return s == "" or "not answerable" in s or "fail to answer" in s


def answer_correct(outputs, reference_outputs):
    """Format-aware match, loosely following MMLongBench-Doc's rule-based scoring."""
    gold, pred = reference_outputs["answer"], outputs.get("answer") or ""
    fmt = reference_outputs["answer_format"]

    if not reference_outputs["answerable"]:
        return {"key": "answer_correct", "score": float(_is_abstain(pred))}
    if _is_abstain(pred):
        return {"key": "answer_correct", "score": 0.0}

    if fmt in ("Int", "Float"):
        g, p = _num(gold), _num(pred)
        ok = g is not None and p is not None and abs(g - p) < 1e-6
    elif fmt == "Str":
        g, p = _norm(gold), _norm(pred)
        g = re.sub(r"^\d+\.\s*", "", g)          # drop list prefixes like "4. "
        ok = g in p or p in g
    else:                                          # List and others: loose containment
        ok = _norm(gold) in _norm(pred) or _norm(pred) in _norm(gold)
    return {"key": "answer_correct", "score": float(ok)}


def abstention(outputs, reference_outputs):
    """1 if the system's abstain/answer decision matches the gold answerability."""
    abstained = _is_abstain(outputs.get("answer") or "")
    return {"key": "abstention_correct",
            "score": float(abstained == (not reference_outputs["answerable"]))}


def page_recall(outputs, reference_outputs):
    gold = set(reference_outputs["evidence_pages"])
    if not gold:
        return {"key": "page_recall", "score": None}
    seen = set(outputs.get("pages_seen", []))
    return {"key": "page_recall", "score": len(gold & seen) / len(gold)}


def page_precision(outputs, reference_outputs):
    gold = set(reference_outputs["evidence_pages"])
    seen = set(outputs.get("pages_seen", []))
    if not gold or not seen:
        return {"key": "page_precision", "score": None}
    return {"key": "page_precision", "score": len(gold & seen) / len(seen)}


def n_attempts(outputs):
    return {"key": "n_attempts", "score": outputs.get("n_attempts", 0)}


def pages_verified(outputs):
    return {"key": "pages_verified", "score": len(outputs.get("pages_seen", []))}