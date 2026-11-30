"""Split documents into overlapping word windows.

Each chunk is prefixed with the document title, so a chunk from the middle of a
document still says which product/issue it belongs to.
"""

from __future__ import annotations

from dataclasses import dataclass

from werkflow.data.techqa import Document


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    index: int
    text: str


def extract_title(text: str) -> str:
    first = text.split("\n", 1)[0]
    title = first.removeprefix("Title:").strip()
    return title.removesuffix("- United States").strip()


def chunk_document(doc: Document, size: int = 200, overlap: int = 40) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("overlap must be in [0, size)")
    title = extract_title(doc.text)
    words = doc.text.split()
    step = size - overlap
    chunks = []
    for i, start in enumerate(range(0, max(len(words) - overlap, 1), step)):
        body = " ".join(words[start : start + size])
        text = body if i == 0 else f"{title}\n{body}"  # first window already contains the title
        chunks.append(Chunk(doc_id=doc.id, index=i, text=text))
    return chunks
