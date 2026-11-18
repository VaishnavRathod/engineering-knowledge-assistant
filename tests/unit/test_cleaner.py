from engineering_assistant.schemas import ExtractedDocument, TextSegment
from engineering_assistant.ingestion.cleaner import clean_document, clean_text


def make_doc(file_type, texts):
    segs = [TextSegment(page_number=i + 1 if file_type == "pdf" else None,
                        section=None if file_type == "pdf" else "Symptoms",
                        text=t) for i, t in enumerate(texts)]
    return ExtractedDocument(document_id="d", file_name=f"x.{file_type}",
                             file_type=file_type, content_hash="h",
                             num_pages=len(segs), segments=segs)


def test_dot_leaders_collapsed():
    assert clean_text("Safety ........ 12") == "Safety 12"


def test_ligatures_fixed():
    assert clean_text("\ufb01rst \ufb02ow") == "first flow"


def test_units_and_identifiers_preserved():
    s = "Max load 25 N·m, area 4 m² at 10 µm, part A-12, G-code"
    assert clean_text(s) == s


def test_hyphenated_line_break_rejoined():
    assert clean_text("mainte-\nnance interval") == "maintenance interval"


def test_blank_runs_collapsed():
    assert clean_text("a\n\n\n\n\nb") == "a\n\nb"


def test_repeated_header_removed_body_kept():
    texts = ["ACME Manual | %d\n" % i
             + "\n".join(f"line {k} of page {chr(97 + i)}" for k in range(8))
             for i in range(12)]
    cleaned, report = clean_document(make_doc("pdf", texts))
    assert all("ACME Manual" not in s.text for s in cleaned.segments)
    assert "line 1 of page a" in cleaned.segments[0].text
    assert report["repeated_patterns"]


def test_toc_page_dropped_and_reported():
    toc = "\n".join(f"Topic number {n} ............ {n}" for n in range(1, 9))
    cleaned, report = clean_document(make_doc("pdf", [toc, "Real procedure text here."]))
    assert report["dropped_toc"] == [1]
    assert len(cleaned.segments) == 1


def test_markdown_headings_not_stripped():
    texts = [f"## Symptoms\ncheck item {i}" for i in range(12)]
    cleaned, _ = clean_document(make_doc("md", texts))
    assert all("## Symptoms" in s.text for s in cleaned.segments)
