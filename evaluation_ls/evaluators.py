import re


def _norm(s):
    return re.sub(r"\s+", " ", str(s).lower().strip().rstrip("."))


def _num(s):
    """Only accept a prediction that is, in full, a number (so 'FLAN-T5' is not read as 5)."""
    s = str(s).strip().rstrip(".")
    m = re.fullmatch(r"-?\d+(?:,\d{3})*(?:\.\d+)?", s)
    return float(m.group().replace(",", "")) if m else None


def _is_abstain(s):
    s = _norm(s)
    return s == "" or "not answerable" in s or "fail to answer" in s


def _skipped(outputs):
    return outputs.get("status") == "skipped"


def answer_correct(outputs, reference_outputs):
    """Format-aware match, loosely following MMLongBench-Doc's rule-based scoring."""
    if _skipped(outputs):                       # oracle condition skips unanswerable rows
        return {"key": "answer_correct", "score": None}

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


def abstained(outputs):
    """1 if the system abstained (empty / 'not answerable'). Use with answerable flag offline."""
    if _skipped(outputs):
        return {"key": "abstained", "score": None}
    return {"key": "abstained", "score": float(_is_abstain(outputs.get("answer") or ""))}


def abstain_recall(outputs, reference_outputs):
    """Unanswerable questions only: did the system correctly abstain?"""
    if reference_outputs["answerable"] or _skipped(outputs):
        return {"key": "abstain_recall", "score": None}
    return {"key": "abstain_recall", "score": float(_is_abstain(outputs.get("answer") or ""))}


def false_abstain(outputs, reference_outputs):
    """Answerable questions only: did the system wrongly give up?"""
    if not reference_outputs["answerable"] or _skipped(outputs):
        return {"key": "false_abstain", "score": None}
    return {"key": "false_abstain", "score": float(_is_abstain(outputs.get("answer") or ""))}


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