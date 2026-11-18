"""Conservative cleaning: remove obvious extraction noise, keep technical content."""
import re
from collections import Counter

from engineering_assistant.schemas import ExtractedDocument
from engineering_assistant.ingestion.loader import EmptyDocument

_LIGATURES = str.maketrans({"\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff",
                            "\ufb03": "ffi", "\ufb04": "ffl"})
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\u00ad]")   # control chars + soft hyphen
_DOT_LEADER = re.compile(r"(?:\s?\.){4,}")                      # "......" or ". . . ."
_SPACES = re.compile(r"[ \t\u00a0]+")
_BLANK_RUNS = re.compile(r"\n{3,}")
_HYPHEN_WRAP = re.compile(r"(?<=[A-Za-z]{2})-\n(?=[a-z]{2})")   # mainte-\nnance


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.translate(_LIGATURES)
    text = _CONTROL.sub("", text)
    text = _HYPHEN_WRAP.sub("", text)
    text = _DOT_LEADER.sub(" ", text)
    text = "\n".join(_SPACES.sub(" ", ln).strip() for ln in text.split("\n"))
    return _BLANK_RUNS.sub("\n\n", text).strip()


def _looks_like_toc(text: str) -> bool:
    lines = [l for l in text.splitlines() if l.strip()]
    if len(lines) < 5:
        return False
    hits = sum(1 for l in lines if _DOT_LEADER.search(l) and l.rstrip()[-1:].isdigit())
    return hits >= 5 and hits / len(lines) >= 0.3


def _norm_line(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())   # page numbers vary; normalise them


def find_repeated_lines(segments, edge: int = 3, min_fraction: float = 0.4,
                        min_pages: int = 10) -> set:
    """Lines that appear near the top/bottom of many pages = headers/footers."""
    if len(segments) < min_pages:
        return set()
    counts = Counter()
    for seg in segments:
        lines = [l for l in seg.text.splitlines() if l.strip()]
        counts.update({_norm_line(l) for l in lines[:edge] + lines[-edge:]})
    return {k for k, c in counts.items() if c >= min_fraction * len(segments)}


def _strip_edges(text: str, repeated: set, edge: int) -> str:
    lines = text.splitlines()
    idx = [i for i, l in enumerate(lines) if l.strip()]
    drop = {i for i in idx[:edge] + idx[-edge:] if _norm_line(lines[i]) in repeated}
    return "\n".join(l for i, l in enumerate(lines) if i not in drop)


def clean_document(doc: ExtractedDocument, strip_repeated: bool = True,
                   drop_toc: bool = True, edge: int = 3):
    """Return (cleaned_document, report). The report lists everything removed."""
    is_pdf = doc.file_type == "pdf"
    repeated = find_repeated_lines(doc.segments, edge) if (strip_repeated and is_pdf) else set()
    report = {"repeated_patterns": sorted(repeated), "dropped_toc": [],
              "dropped_empty": [],
              "chars_before": sum(len(s.text) for s in doc.segments)}

    kept = []
    for seg in doc.segments:
        where = seg.page_number or seg.section
        if drop_toc and _looks_like_toc(seg.text):
            report["dropped_toc"].append(where)
            continue
        text = _strip_edges(seg.text, repeated, edge) if repeated else seg.text
        text = clean_text(text)
        if not text:
            report["dropped_empty"].append(where)
            continue
        kept.append(seg.model_copy(update={"text": text}))

    if not kept:
        raise EmptyDocument(f"{doc.file_name}: nothing left after cleaning")
    report["chars_after"] = sum(len(s.text) for s in kept)
    return doc.model_copy(update={"segments": kept}), report
