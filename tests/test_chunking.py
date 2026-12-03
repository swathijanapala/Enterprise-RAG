from app.ingestion.chunking.splitter import chunk_text


def test_no_chunk_exceeds_the_size_limit():
    text = "\n".join(f"line {i} " + "word " * 30 for i in range(200))   # no blank lines at all (like HTML)
    chunks = chunk_text(text, chunk_size=500)
    assert len(chunks) > 1 and all(len(c) <= 500 for c in chunks)


def test_one_very_long_line_is_cut_at_word_boundaries():
    chunks = chunk_text("word " * 1000, chunk_size=300)
    assert all(len(c) <= 300 for c in chunks)
    assert all(not c.endswith("wor") for c in chunks)   # never cut in the middle of a word


def test_small_paragraphs_are_packed_together():
    chunks = chunk_text("a\n\nb\n\nc", chunk_size=1500)
    assert chunks == ["a\nb\nc"]


def test_empty_text_gives_no_chunks():
    assert chunk_text("   \n\n ") == []
