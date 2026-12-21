import pytest
from app.core.exceptions import BadRequestError, PayloadTooLargeError
from app.rag.bm25_index import BM25IndexManager
from app.rag.chunking import chunk_pages, compute_chunking_hash
from app.services.document_service import sanitize_filename, validate_file_content


def test_chunk_pages_strategies() -> None:
    pages = [
        ("First sentence. Second sentence.\n\nThird paragraph with more words here.", {"page": 1})
    ]
    for strategy in ("fixed", "recursive", "sentence"):
        chunks = chunk_pages(
            pages,
            strategy=strategy,  # type: ignore[arg-type]
            chunk_size=128,
            chunk_overlap=16,
        )
        assert len(chunks) >= 1
        assert all(c["content"] for c in chunks)
        assert chunks[0]["metadata"] == {"page": 1}

    assert compute_chunking_hash("recursive", 512, 64) == compute_chunking_hash(
        "recursive", 512, 64
    )
    assert compute_chunking_hash("recursive", 512, 64) != compute_chunking_hash(
        "recursive", 256, 64
    )


def test_bm25_index_and_invalidation() -> None:
    mgr = BM25IndexManager()
    chunks = [
        {"_id": "1", "content": "Customers can request a refund within 30 days."},
        {"_id": "2", "content": "Password resets are handled via single sign-on."},
    ]
    res = mgr.search("p1", chunks, "refund policy days", top_k=2)
    assert len(res) >= 1
    assert res[0][0]["_id"] == "1"
    assert res[0][2] == 1

    v1 = mgr.get_version("p1")
    v2 = mgr.invalidate("p1")
    assert v2 == v1 + 1


def test_upload_validation_rejects_disguised_exe_and_oversized() -> None:
    with pytest.raises(BadRequestError):
        validate_file_content("evil.pdf", b"MZ\x90\x00fake exe", 1024 * 1024)

    with pytest.raises(BadRequestError):
        validate_file_content("script.exe", b"hello", 1024 * 1024)

    with pytest.raises(PayloadTooLargeError):
        validate_file_content("big.txt", b"a" * 2048, 1024)

    with pytest.raises(BadRequestError):
        validate_file_content("../../my report (1).md", b"# Refund Policy\n30 days.", 1024 * 1024)

    with pytest.raises(BadRequestError):
        validate_file_content("evil\x00.txt", b"hello", 1024 * 1024)

    safe, ftype = validate_file_content("my report (1).md", b"# Refund Policy\n30 days.", 1024 * 1024)
    assert ftype == "md"
    assert safe == "my_report_1_.md"
    assert sanitize_filename("../etc/passwd.txt") == "passwd.txt"
