import hashlib
import io
from pathlib import Path
from typing import Any

from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.core.exceptions import BadRequestError
from app.schemas.pipeline import ChunkStrategy

MAX_PDF_PAGES = 500
MAX_EXTRACTED_CHARS = 5_000_000


def compute_chunking_hash(strategy: str, chunk_size: int, chunk_overlap: int) -> str:
    raw = f"{strategy}:{chunk_size}:{chunk_overlap}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def extract_text_from_bytes(raw: bytes, file_type: str) -> list[tuple[str, dict[str, Any]]]:
    if file_type == "pdf":
        reader = PdfReader(io.BytesIO(raw))
        if len(reader.pages) > MAX_PDF_PAGES:
            raise BadRequestError(
                f"PDF exceeds maximum supported page count ({MAX_PDF_PAGES})",
                code="pdf_too_many_pages",
            )
        pages: list[tuple[str, dict[str, Any]]] = []
        total_chars = 0
        for idx, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                total_chars += len(text)
                if total_chars > MAX_EXTRACTED_CHARS:
                    raise BadRequestError(
                        "Extracted PDF text exceeds maximum supported size",
                        code="pdf_text_too_large",
                    )
                pages.append((text, {"page": idx + 1}))
        return pages

    content = raw.decode("utf-8", errors="replace").strip()
    if not content:
        return []
    return [(content, {})]


def extract_text_from_file(path: Path, file_type: str) -> list[tuple[str, dict[str, Any]]]:
    return extract_text_from_bytes(path.read_bytes(), file_type)


def chunk_pages(
    pages: list[tuple[str, dict[str, Any]]],
    *,
    strategy: ChunkStrategy,
    chunk_size: int,
    chunk_overlap: int,
) -> list[dict[str, Any]]:
    if strategy == "fixed":
        splitter: CharacterTextSplitter | RecursiveCharacterTextSplitter = CharacterTextSplitter(
            separator="",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
    elif strategy == "sentence":
        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
    else:
        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", " ", ""],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )

    chunks: list[dict[str, Any]] = []
    chunk_idx = 0
    for page_text, meta in pages:
        for piece in splitter.split_text(page_text):
            cleaned = piece.strip()
            if not cleaned:
                continue
            chunks.append(
                {
                    "chunk_index": chunk_idx,
                    "content": cleaned,
                    "metadata": dict(meta),
                }
            )
            chunk_idx += 1
    return chunks
