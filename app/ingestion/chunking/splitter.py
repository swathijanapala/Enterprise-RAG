from typing import Iterator, List

import logfire


def _pieces(text: str, chunk_size: int) -> Iterator[str]:
    """
    Break text into pieces no longer than chunk_size, keeping the most natural boundaries:
    paragraphs (blank lines) first, then single lines, then words.
    Without the last two steps, a document without blank lines (HTML pages, Word files)
    became ONE huge chunk: too big to embed well and useless for precise retrieval.
    """
    for paragraph in text.split("\n\n"):
        if len(paragraph) <= chunk_size:
            yield paragraph
            continue
        for line in paragraph.split("\n"):
            while len(line) > chunk_size:
                cut = line.rfind(" ", 0, chunk_size)
                cut = cut if cut > 0 else chunk_size     # no space at all: hard cut
                yield line[:cut]
                line = line[cut:].lstrip()
            yield line


def chunk_text(text: str, chunk_size: int = 1500) -> List[str]:
    """
    Paragraph-aware chunker: packs consecutive pieces together until the next one
    would exceed chunk_size. Every chunk is at most chunk_size characters.
    """
    with logfire.span("✂️ Text Chunking", text_length=len(text)):
        if not text.strip():
            return []

        chunks = []
        current = ""
        for piece in _pieces(text, chunk_size):
            piece = piece.strip()
            if not piece:
                continue
            if current and len(current) + 1 + len(piece) > chunk_size:
                chunks.append(current)
                current = piece
            else:
                current = f"{current}\n{piece}" if current else piece
        if current:
            chunks.append(current)

        logfire.info(f"✅ Generated {len(chunks)} chunks")
        return chunks
