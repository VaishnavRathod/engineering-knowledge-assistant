import pytest
from engineering_assistant.schemas import ExtractedDocument, TextSegment
from engineering_assistant.ingestion.chunker import Chunker


def count_words(texts):
    return [len(t.split()) for t in texts]


def make_doc(texts, pdf=True):
    segs = [TextSegment(page_number=i + 1 if pdf else None,
                        section=None if pdf else f"S{i}", text=t)
            for i, t in enumerate(texts)]
    return ExtractedDocument(document_id="doc_abc", file_name="m.pdf", file_type="pdf",
                             content_hash="h", num_pages=len(segs), segments=segs)


def lines(n, words=5):
    return "\n".join(f"line{i} " + " ".join("w" for _ in range(words - 1)) for i in range(n))


def sentences(n):
    """Each sentence is hard-wrapped over two lines, like a PDF."""
    return "\n".join(f"Sentence {k} begins here and\nthen it ends here." for k in range(n))


def test_chunks_respect_max_tokens():
    ch = Chunker(count_words, max_tokens=50, overlap_tokens=10)
    chunks = ch.chunk_document(make_doc([lines(100)]))
    assert len(chunks) > 1
    assert all(c.token_count <= 50 for c in chunks)


def test_consecutive_chunks_overlap():
    ch = Chunker(count_words, max_tokens=50, overlap_tokens=10)
    chunks = ch.chunk_document(make_doc([lines(100)]))
    last_line = chunks[0].text.splitlines()[-1]
    assert last_line in chunks[1].text.splitlines()


def test_no_text_is_lost():
    ch = Chunker(count_words, max_tokens=50, overlap_tokens=10)
    chunks = ch.chunk_document(make_doc([lines(100)]))
    seen = {l for c in chunks for l in c.text.splitlines()}
    assert all(f"line{i} w w w w" in seen for i in range(100))


def test_metadata_ids_and_pages():
    ch = Chunker(count_words, max_tokens=50, overlap_tokens=10)
    chunks = ch.chunk_document(make_doc([lines(30), lines(30)]))
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert all(c.text.strip() for c in chunks)
    assert {c.page_number for c in chunks} == {1, 2}
    assert all(c.document_name == "m.pdf" for c in chunks)
    pages = [c.page_number for c in chunks]
    assert pages == sorted(pages)          # a chunk never mixes pages


def test_ids_are_stable():
    ch = Chunker(count_words, max_tokens=50, overlap_tokens=10)
    a = [c.chunk_id for c in ch.chunk_document(make_doc([lines(40)]))]
    b = [c.chunk_id for c in ch.chunk_document(make_doc([lines(40)]))]
    assert a == b


def test_very_long_line_is_split():
    ch = Chunker(count_words, max_tokens=50, overlap_tokens=10)
    chunks = ch.chunk_document(make_doc([" ".join(f"w{i}" for i in range(120))]))
    assert len(chunks) >= 3
    assert all(c.token_count <= 50 for c in chunks)


def test_units_bigger_than_overlap_still_terminates():
    ch = Chunker(count_words, max_tokens=50, overlap_tokens=10)
    text = "\n".join(" ".join(f"x{i}_{j}" for j in range(40)) for i in range(5))
    chunks = ch.chunk_document(make_doc([text]))
    assert len(chunks) == 5


def test_blank_segment_gives_no_chunks():
    ch = Chunker(count_words)
    assert ch.chunk_document(make_doc(["\n\n  \n"])) == []


def test_bad_settings_rejected():
    with pytest.raises(ValueError):
        Chunker(count_words, max_tokens=50, overlap_tokens=50)


# ---- v2: sentence snapping and junk-page removal -------------------------
def test_snapping_ends_chunks_at_sentence_ends():
    on = Chunker(count_words, max_tokens=43, overlap_tokens=10, snap_to_sentences=True)
    off = Chunker(count_words, max_tokens=43, overlap_tokens=10, snap_to_sentences=False)
    doc = make_doc([sentences(12)])
    assert all(c.text.endswith(".") for c in on.chunk_document(doc))
    assert any(not c.text.endswith(".") for c in off.chunk_document(doc))


def test_snapping_starts_chunks_at_sentence_starts():
    on = Chunker(count_words, max_tokens=43, overlap_tokens=10, snap_to_sentences=True)
    chunks = on.chunk_document(make_doc([sentences(12)]))
    assert all(c.text.startswith("Sentence") for c in chunks)


def test_snapping_never_loses_text_or_exceeds_budget():
    on = Chunker(count_words, max_tokens=43, overlap_tokens=10, snap_to_sentences=True)
    chunks = on.chunk_document(make_doc([sentences(12)]))
    seen = {l for c in chunks for l in c.text.splitlines()}
    assert all(f"Sentence {k} begins here and" in seen for k in range(12))
    assert all(c.token_count <= 43 for c in chunks)


def test_snapping_changes_chunk_ids():
    on = Chunker(count_words, snap_to_sentences=True)
    off = Chunker(count_words, snap_to_sentences=False)
    assert on.config != off.config


def test_junk_pdf_page_is_dropped_and_reported():
    ch = Chunker(count_words, min_tokens=10)
    doc = make_doc(["Intentionally Left Blank\nPage viii", lines(30)])
    chunks = ch.chunk_document(doc)
    assert {c.page_number for c in chunks} == {2}
    assert ch.dropped and ch.dropped[0][1] == 1


def test_short_markdown_section_is_kept():
    ch = Chunker(count_words, min_tokens=10)
    chunks = ch.chunk_document(make_doc(["## Notes\nCheck bearings"], pdf=False))
    assert len(chunks) == 1


def test_tiny_tail_of_a_longer_page_is_kept():
    ch = Chunker(count_words, max_tokens=50, overlap_tokens=10, min_tokens=10)
    text = lines(10) + "\nof operation, or"     # 50 tokens + a 3-token tail
    chunks = ch.chunk_document(make_doc([text]))
    assert any("of operation, or" in c.text for c in chunks)
