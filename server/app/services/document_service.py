import asyncio
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import magic
from fastapi import UploadFile

from app.core.config import Settings
from app.core.exceptions import BadRequestError, NotFoundError, PayloadTooLargeError
from app.core.logging import get_logger
from app.db import gridfs as gridfs_storage
from app.rag.bm25_index import bm25_manager
from app.rag.chunking import chunk_pages, compute_chunking_hash, extract_text_from_bytes
from app.rag.embeddings import EmbeddingProvider
from app.repositories.document_repo import DocumentRepository
from app.repositories.job_repo import JobRepository
from app.repositories.project_repo import ProjectRepository
from app.schemas.common import PaginatedResponse
from app.schemas.document import DocumentResponse
from app.schemas.pipeline import PipelineConfig

logger = get_logger(__name__)

_ALLOWED_EXTENSIONS = {".pdf": "pdf", ".txt": "txt", ".md": "md"}
_ALLOWED_MIMES = {
    "pdf": {"application/pdf"},
    "txt": {"text/plain", "application/octet-stream", "text/x-python", "text/markdown"},
    "md": {"text/plain", "text/markdown", "text/x-markdown", "application/octet-stream"},
}
_FILENAME_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(name: str) -> str:
    base = Path(name).name.strip()
    cleaned = _FILENAME_SANITIZE_RE.sub("_", base)
    return cleaned[:120] or "document.txt"


def validate_file_content(filename: str, raw: bytes, max_bytes: int) -> tuple[str, str]:
    if (
        "\x00" in filename
        or "%00" in filename.lower()
        or ".." in filename
        or "/" in filename
        or "\\" in filename
    ):
        raise BadRequestError(
            "Invalid filename: path traversal and null bytes are not allowed",
            code="invalid_filename",
        )
    if len(raw) == 0:
        raise BadRequestError(f"File '{filename}' is empty", code="empty_file")
    if len(raw) > max_bytes:
        raise PayloadTooLargeError(
            f"File '{filename}' exceeds maximum size of {max_bytes} bytes"
        )

    ext = Path(filename).suffix.lower()
    if ext not in _ALLOWED_EXTENSIONS:
        raise BadRequestError(
            f"Unsupported file extension '{ext}'. Allowed: pdf, txt, md",
            code="unsupported_file_type",
        )
    file_type = _ALLOWED_EXTENSIONS[ext]

    # Magic bytes check for PDF and executable rejection
    if raw[:2] == b"MZ" or raw[:4] == b"\x7fELF":
        raise BadRequestError(
            f"Executable content is not allowed in '{filename}'",
            code="invalid_file_content",
        )

    if file_type == "pdf":
        if not raw.startswith(b"%PDF-"):
            raise BadRequestError(
                f"File '{filename}' does not have valid PDF magic bytes",
                code="invalid_file_content",
            )
    else:
        # Text / Markdown must be decodable UTF-8/text without null bytes
        if b"\x00" in raw[:4096]:
            raise BadRequestError(
                f"File '{filename}' contains binary null bytes",
                code="invalid_file_content",
            )

    detected_mime = magic.from_buffer(raw[:4096], mime=True) or ""
    if file_type == "pdf" and detected_mime not in _ALLOWED_MIMES["pdf"]:
        raise BadRequestError(
            f"File '{filename}' MIME type '{detected_mime}' does not match PDF",
            code="invalid_mime_type",
        )
    if file_type in {"txt", "md"} and not (
        detected_mime.startswith("text/") or detected_mime in _ALLOWED_MIMES[file_type]
    ):
        raise BadRequestError(
            f"File '{filename}' MIME type '{detected_mime}' is not valid text",
            code="invalid_mime_type",
        )

    return sanitize_filename(filename), file_type


def to_document_response(doc: dict[str, Any]) -> DocumentResponse:
    return DocumentResponse(
        id=str(doc["_id"]),
        project_id=doc["project_id"],
        filename=doc["filename"],
        file_type=doc["file_type"],
        size=int(doc["size"]),
        status=doc["status"],
        chunk_count=int(doc.get("chunk_count", 0)),
        error=doc.get("error"),
        created_at=doc["created_at"],
        updated_at=doc["updated_at"],
    )


class DocumentService:
    def __init__(
        self,
        *,
        project_repo: ProjectRepository,
        doc_repo: DocumentRepository,
        job_repo: JobRepository,
        settings: Settings,
    ) -> None:
        self.project_repo = project_repo
        self.doc_repo = doc_repo
        self.job_repo = job_repo
        self.settings = settings

    async def prepare_uploads(
        self, owner_id: str, project_id: str, files: list[UploadFile]
    ) -> tuple[list[DocumentResponse], str, list[str]]:
        proj = await self.project_repo.get_by_id(owner_id, project_id)
        if proj is None:
            raise NotFoundError("Project not found")
        if not files:
            raise BadRequestError("At least one file is required")

        existing_count = await self.doc_repo.count_by_project(owner_id, project_id)
        if existing_count + len(files) > self.settings.max_docs_per_project:
            raise BadRequestError(
                f"Project document limit ({self.settings.max_docs_per_project}) exceeded",
                code="doc_limit_exceeded",
            )

        created_docs: list[dict[str, Any]] = []
        for upload in files:
            raw = await upload.read(self.settings.max_upload_bytes + 1)
            orig_name = upload.filename or "document.txt"
            safe_name, file_type = validate_file_content(
                orig_name, raw, self.settings.max_upload_bytes
            )
            stored_name = f"{uuid.uuid4().hex}.{file_type}"
            gridfs_id = await gridfs_storage.upload_bytes(
                self.doc_repo.documents.database,
                filename=safe_name,
                data=raw,
                metadata={
                    "owner_id": owner_id,
                    "project_id": project_id,
                    "stored_name": stored_name,
                    "file_type": file_type,
                },
            )

            doc = await self.doc_repo.create_document(
                owner_id=owner_id,
                project_id=project_id,
                filename=safe_name,
                stored_name=stored_name,
                gridfs_id=gridfs_id,
                file_type=file_type,
                size=len(raw),
            )
            created_docs.append(doc)

        doc_ids = [str(d["_id"]) for d in created_docs]
        job = await self.job_repo.create(
            owner_id=owner_id,
            job_type="ingest_documents",
            result_ref={"project_id": project_id, "document_ids": doc_ids},
        )
        return [to_document_response(d) for d in created_docs], str(job["_id"]), doc_ids

    async def list_documents(
        self, owner_id: str, project_id: str, *, limit: int = 50, cursor: str | None = None
    ) -> PaginatedResponse[DocumentResponse]:
        proj = await self.project_repo.get_by_id(owner_id, project_id)
        if proj is None:
            raise NotFoundError("Project not found")
        rows, next_cursor, total = await self.doc_repo.list_by_project(
            owner_id, project_id, limit=limit, cursor=cursor
        )
        return PaginatedResponse(
            items=[to_document_response(r) for r in rows],
            next_cursor=next_cursor,
            total=total,
        )

    async def delete_document(self, owner_id: str, document_id: str) -> None:
        deleted = await self.doc_repo.delete_document(owner_id, document_id)
        if deleted is None:
            raise NotFoundError("Document not found")
        if deleted.get("gridfs_id"):
            await gridfs_storage.delete_file(
                self.doc_repo.documents.database, deleted["gridfs_id"]
            )
        if deleted.get("stored_name"):
            file_path = Path(self.settings.upload_dir) / deleted["stored_name"]
            await asyncio.to_thread(file_path.unlink, True)
        bm25_manager.invalidate(deleted["project_id"])

    async def queue_reprocess(self, owner_id: str, document_id: str) -> str:
        doc = await self.doc_repo.get_by_id(owner_id, document_id)
        if doc is None:
            raise NotFoundError("Document not found")
        await self.doc_repo.update_status(owner_id, document_id, status="queued")
        job = await self.job_repo.create(
            owner_id=owner_id,
            job_type="reprocess_document",
            result_ref={"project_id": doc["project_id"], "document_ids": [document_id]},
        )
        return str(job["_id"])

    async def ingest_documents_job(
        self,
        *,
        owner_id: str,
        project_id: str,
        document_ids: list[str],
        job_id: str,
        embedder: EmbeddingProvider,
    ) -> None:
        await self.job_repo.update_status(owner_id, job_id, status="running", progress=5)
        try:
            pipe_doc = await self.project_repo.get_current_pipeline(owner_id, project_id)
            cfg = PipelineConfig(**pipe_doc["config"]) if pipe_doc else PipelineConfig()
            chunking_hash = compute_chunking_hash(
                cfg.chunk_strategy, cfg.chunk_size, cfg.chunk_overlap
            )

            total_docs = max(len(document_ids), 1)
            for idx, doc_id in enumerate(document_ids):
                await self._ingest_single_document(
                    owner_id=owner_id,
                    project_id=project_id,
                    document_id=doc_id,
                    cfg=cfg,
                    chunking_hash=chunking_hash,
                    embedder=embedder,
                )
                progress = int(((idx + 1) / total_docs) * 95)
                await self.job_repo.update_status(
                    owner_id, job_id, status="running", progress=progress
                )

            bm25_manager.invalidate(project_id)
            await self.job_repo.update_status(
                owner_id,
                job_id,
                status="done",
                progress=100,
                result_ref={"project_id": project_id, "document_ids": document_ids},
            )
        except Exception as exc:
            logger.exception("Document ingestion job failed", extra={"job_id": job_id})
            await self.job_repo.update_status(
                owner_id,
                job_id,
                status="failed",
                error=f"Ingestion failed: {type(exc).__name__}: {str(exc)[:200]}",
            )

    async def _ingest_single_document(
        self,
        *,
        owner_id: str,
        project_id: str,
        document_id: str,
        cfg: PipelineConfig,
        chunking_hash: str,
        embedder: EmbeddingProvider,
    ) -> None:
        doc = await self.doc_repo.get_by_id(owner_id, document_id)
        if doc is None:
            return
        await self.doc_repo.update_status(owner_id, document_id, status="processing")
        try:
            gridfs_id = doc.get("gridfs_id")
            if gridfs_id:
                raw_bytes = await gridfs_storage.download_bytes(
                    self.doc_repo.documents.database, gridfs_id
                )
            else:
                file_path = Path(self.settings.upload_dir) / doc["stored_name"]
                raw_bytes = await asyncio.to_thread(file_path.read_bytes)
            pages = await asyncio.to_thread(
                extract_text_from_bytes, raw_bytes, doc["file_type"]
            )
            chunks = await asyncio.to_thread(
                chunk_pages,
                pages,
                strategy=cfg.chunk_strategy,
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
            )

            # Resumable ingestion: remove stale chunks from older chunking configs,
            # skip chunks already embedded for the current chunking_hash.
            await self.doc_repo.delete_stale_chunks(owner_id, document_id, chunking_hash)
            existing_indices = await self.doc_repo.get_existing_chunk_indices(
                owner_id, document_id, chunking_hash
            )
            pending_chunks = [c for c in chunks if c["chunk_index"] not in existing_indices]

            batch_size = 16
            for i in range(0, len(pending_chunks), batch_size):
                batch = pending_chunks[i : i + batch_size]
                vectors = await embedder.embed_documents([c["content"] for c in batch])
                now = datetime.now(UTC)
                chunk_docs = [
                    {
                        "owner_id": owner_id,
                        "project_id": project_id,
                        "document_id": document_id,
                        "filename": doc["filename"],
                        "chunk_index": c["chunk_index"],
                        "content": c["content"],
                        "embedding": vec,
                        "embedding_model": embedder.model_name,
                        "dimension": embedder.dimension,
                        "chunking_hash": chunking_hash,
                        "metadata": c["metadata"],
                        "created_at": now,
                    }
                    for c, vec in zip(batch, vectors, strict=True)
                ]
                await self.doc_repo.insert_chunks(chunk_docs)

            await self.doc_repo.update_status(
                owner_id, document_id, status="ready", chunk_count=len(chunks), error=None
            )
        except Exception as exc:
            await self.doc_repo.update_status(
                owner_id,
                document_id,
                status="failed",
                error=f"{type(exc).__name__}: {str(exc)[:200]}",
            )
            raise
