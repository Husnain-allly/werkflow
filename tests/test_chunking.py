from werkflow.chunking import chunk_document, extract_title
from werkflow.data.techqa import Document


def make_doc(n_words: int) -> Document:
    body = " ".join(f"w{i}" for i in range(n_words))
    return Document(id="d1", text=f"Title: Pump X200 error E42 - United States\n\n{body}")


def test_title_extraction():
    assert extract_title(make_doc(5).text) == "Pump X200 error E42"


def test_short_doc_is_one_chunk():
    assert len(chunk_document(make_doc(50), size=200, overlap=40)) == 1


def test_chunks_overlap_and_cover_everything():
    doc = make_doc(500)
    chunks = chunk_document(doc, size=200, overlap=40)
    all_words = set(doc.text.split())
    covered = set(w for c in chunks for w in c.text.split())
    assert all_words <= covered
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_later_chunks_carry_title():
    chunks = chunk_document(make_doc(500), size=200, overlap=40)
    assert all(c.text.startswith("Pump X200 error E42") for c in chunks[1:])
