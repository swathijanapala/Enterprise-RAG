import logfire


def _parse_docx(file_path: str) -> str:
    import docx  # python-docx

    document = docx.Document(file_path)
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:            # tables hold real content in docs (e.g. field lists)
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def _parse_pptx(file_path: str) -> str:
    from pptx import Presentation            # python-pptx

    parts = []
    for slide in Presentation(file_path).slides:
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                parts.append(shape.text_frame.text.strip())
            elif getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        parts.append(" | ".join(cells))
    return "\n".join(parts)


def parse_office(file_path: str) -> str:
    """
    Parses Office documents (.docx, .pptx) with python-docx / python-pptx.

    Why not the `unstructured` library: it crashed the whole Python process on these files
    (a native-code crash, so no Python error and no log line: ingestion just stopped).
    python-docx and python-pptx read the XML inside the file directly, are small, and are stable.
    """
    with logfire.span("📄 Office Document Parsing", filename=file_path):
        ext = file_path.lower().rsplit(".", 1)[-1]
        full_text = _parse_docx(file_path) if ext == "docx" else _parse_pptx(file_path)
        if not full_text.strip():
            logfire.warning(f"⚠️ No text extracted from {file_path}")
        else:
            logfire.info(f"✅ Successfully parsed {len(full_text)} characters")
        return full_text
