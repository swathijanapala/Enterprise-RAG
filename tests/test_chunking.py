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


def _words(text):
    return "".join(text.split())


def test_long_line_is_cut_at_sentence_ends():
    text = " ".join(["The Metrics Server collects resource metrics from kubelets."] * 100)   # one line
    chunks = chunk_text(text, chunk_size=500)
    assert max(map(len, chunks)) <= 500
    assert all(c.endswith(".") for c in chunks)            # cut after a sentence end, not mid-sentence
    assert _words("".join(chunks)) == _words(text)        # nothing lost or duplicated


def test_single_word_longer_than_chunk_size_is_hard_cut():
    assert [len(c) for c in chunk_text("x" * 3200, chunk_size=1500)] == [1500, 1500, 200]


def test_text_around_a_long_paragraph_keeps_its_order():
    long_par = "\n".join(f"step {i} of the HPA walkthrough" for i in range(200))
    text = "Intro paragraph.\n\n" + long_par + "\n\nClosing paragraph."
    chunks = chunk_text(text, chunk_size=1000)
    assert max(map(len, chunks)) <= 1000
    assert chunks[0].startswith("Intro paragraph.") and chunks[-1].endswith("Closing paragraph.")
    assert _words("".join(chunks)) == _words(text)
