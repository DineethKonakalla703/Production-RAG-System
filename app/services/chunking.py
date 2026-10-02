"""Document chunking and text cleaning service."""

import re
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.config import get_settings


def clean_text(raw_text: str) -> str:
    """Normalize extracted document text.

    Removes null bytes and control characters while preserving sentence
    and paragraph breaks.
    """
    if not raw_text:
        return ""
    # Strip null characters and exotic controls
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", raw_text)
    # Replace non-breaking spaces with standard spaces
    text = text.replace("\xa0", " ")
    # Normalize multiple carriage returns and line endings
    text = re.sub(r"\r\n|\r", "\n", text)
    # Collapse 3 or more newlines into 2 (paragraph break)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse multiple consecutive spaces or tabs
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def chunk_document(
    text: str,
    filename: str,
    document_id: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> List[Document]:
    """Split cleaned text into LangChain Documents with complete metadata."""
    settings = get_settings()
    size = chunk_size or settings.CHUNK_SIZE
    overlap = chunk_overlap or settings.CHUNK_OVERLAP

    cleaned = clean_text(text)
    if not cleaned:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
    )

    raw_chunks = splitter.split_text(cleaned)
    total_chunks = len(raw_chunks)

    documents: List[Document] = []
    current_char = 0
    for idx, chunk_str in enumerate(raw_chunks):
        # Locate chunk position approximately in cleaned text
        start_char = cleaned.find(chunk_str, max(0, current_char - overlap))
        if start_char == -1:
            start_char = current_char
        end_char = start_char + len(chunk_str)
        current_char = end_char

        doc = Document(
            page_content=chunk_str,
            metadata={
                "chunk_id": f"{document_id}_chunk_{idx}",
                "document_id": document_id,
                "filename": filename,
                "chunk_index": idx,
                "total_chunks": total_chunks,
                "start_char": start_char,
                "end_char": end_char,
            },
        )
        documents.append(doc)

    return documents
