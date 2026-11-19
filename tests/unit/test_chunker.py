import pytest
from engineering_assistant.schemas import ExtractedDocument, TextSegment
from engineering_assistant.ingestion.chunker import Chunker


def count_words(texts):
    return [len(t.split()) for t in texts]


def make_doc(texts):
    segs = [TextSegment(page_number=i + 1, text=t) for i, t in enumerate(texts)]
    return ExtractedDocument(document_id="doc_abc", file_name="m.pdf", file_type="pdf",
                             content_hash="h", num_pages=len(segs), segments=segs)


def lines(n, words=5):
    return "\n".join(f"line{i} " + " ".join("w" * 1 for _ in range(words - 1)) for i in range(n))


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
    # a chunk never mixes pages: page-2 chunks start after all page-1 chunks
    pages = [c.page_number for c in chunks]
    assert pages == sorted(pages)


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
