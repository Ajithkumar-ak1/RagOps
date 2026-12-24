from app.guardrails.citations import (
    apply_citations_and_pii,
    filter_citations_by_support,
)
from app.rag.prompt import build_rag_messages
from app.rag.retriever import RetrievedChunk
from app.schemas.pipeline import PipelineConfig


def _make_chunk(cid: str, content: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        document_id="doc1",
        filename="resume.pdf",
        page=1,
        content=content,
        dense_rank=1,
        bm25_rank=1,
        fused_score=0.9,
        chunk_index=0,
    )


def test_system_prompt_contains_no_cite_on_missing_answer_rule() -> None:
    msgs = build_rag_messages(
        question="Do they know AWS?",
        chunks=[_make_chunk("c1", "Experience with Python and FastAPI.")],
        config=PipelineConfig(),
    )
    assert "Do not cite sources when the context does not contain the answer." in msgs[0].content


def test_refusal_strips_all_numeric_citations_and_empties_citations_list() -> None:
    chunks = [_make_chunk(f"chunk_{i}", f"Content {i}") for i in range(1, 9)]
    out = apply_citations_and_pii(
        raw_answer="The provided context does not mention any AWS experience [1][2][3][4][5][6][7][8].",
        chunks=chunks,
        pii_mode="mask",
    )
    assert out.answer == "The provided context does not mention any AWS experience."
    assert out.citations == []


def test_filter_citations_by_support_drops_unrelied_chunks_and_renumbers() -> None:
    citations = [
        {"chunk_id": "c1", "document_name": "a.pdf", "chunk_index": 0, "page_or_index": 0},
        {"chunk_id": "c2", "document_name": "b.pdf", "chunk_index": 1, "page_or_index": 1},
    ]
    ans, kept = filter_citations_by_support(
        "The backend uses FastAPI [1] and Redis [2].",
        citations,
        supported_chunk_ids={"c2"},
    )
    assert ans == "The backend uses FastAPI and Redis [1]."
    assert [c["chunk_id"] for c in kept] == ["c2"]

    # When support info is None, keep current behavior unchanged
    ans_same, kept_same = filter_citations_by_support(
        "The backend uses FastAPI [1] and Redis [2].",
        citations,
        supported_chunk_ids=None,
    )
    assert ans_same == "The backend uses FastAPI [1] and Redis [2]."
    assert len(kept_same) == 2
