from app.guardrails.pii import process_pii
from app.schemas.pipeline import DEFAULT_PII_ENTITIES, PipelineConfig


def test_default_pii_entities_exclude_person_and_location() -> None:
    assert "EMAIL_ADDRESS" in DEFAULT_PII_ENTITIES
    assert "PHONE_NUMBER" in DEFAULT_PII_ENTITIES
    assert "CREDIT_CARD" in DEFAULT_PII_ENTITIES
    assert "US_SSN" in DEFAULT_PII_ENTITIES
    assert "PERSON" not in DEFAULT_PII_ENTITIES
    assert "LOCATION" not in DEFAULT_PII_ENTITIES

    cfg = PipelineConfig()
    assert "PERSON" not in cfg.pii_entities
    assert "LOCATION" not in cfg.pii_entities


def test_pii_allowlist_preserves_ai_rag_and_custom_terms() -> None:
    text = "PayNudge is an AI-assisted RAG platform using LLM, ML, NLP, and API tools."
    # Even when PERSON and LOCATION are opted in, allow-listed terms must not be masked
    res = process_pii(
        text,
        mode="mask",
        entities=[*DEFAULT_PII_ENTITIES, "PERSON", "LOCATION"],
        allow_list=["PayNudge"],
    )
    assert res.text == text
    assert res.total_entities == 0


def test_pii_masks_real_email_and_phone() -> None:
    text = "Reach me at alice.smith@example.com or 415-555-0199."
    res = process_pii(text, mode="mask")
    assert "alice.smith@example.com" not in res.text
    assert "415-555-0199" not in res.text
    assert "<EMAIL_ADDRESS>" in res.text
    assert "<PHONE_NUMBER>" in res.text


def test_pii_ajith_kumar_consistent_across_repeated_runs() -> None:
    text = "Ajith Kumar built an AI-assisted RAG platform."
    entities = [*DEFAULT_PII_ENTITIES, "PERSON", "LOCATION"]
    outputs = [process_pii(text, mode="mask", entities=entities).text for _ in range(5)]
    assert len(set(outputs)) == 1
    assert "AI-assisted RAG platform" in outputs[0]


def test_citations_never_masked_and_structured_shape() -> None:
    from app.guardrails.citations import build_structured_citations, render_answer_with_citations
    from app.rag.retriever import RetrievedChunk

    chunk_id = "6b2763bf3090afb7dab9f18a"
    chunks = [
        RetrievedChunk(
            chunk_id=chunk_id,
            document_id="6b2763bf3090afb7dab9f100",
            filename="resume.pdf",
            page=None,
            chunk_index=4,
            content="Ajith Kumar is an AI Engineer.",
            dense_rank=1,
            bm25_rank=1,
            fused_score=0.032,
        )
    ]
    raw_answer = f"The candidate is an AI Engineer [{chunk_id}]. Reach him at alice@example.com."
    rendered, structured = render_answer_with_citations(
        raw_answer=raw_answer,
        chunks=chunks,
        pii_mode="mask",
        pii_entities=[*DEFAULT_PII_ENTITIES, "PERSON", "LOCATION"],
    )
    assert chunk_id not in rendered
    assert "<LOCATION>" not in rendered
    assert "<PERSON>" not in rendered
    assert "<EMAIL_ADDRESS>" in rendered
    assert "[1]" in rendered
    assert len(structured) == 1
    assert structured[0]["chunk_id"] == chunk_id
    assert structured[0]["document_name"] == "resume.pdf"
    assert structured[0]["chunk_index"] == 4
    assert structured[0]["page_or_index"] == 4
    for cit in structured:
        assert "<" not in str(cit["document_name"])
        assert "<" not in str(cit["page_or_index"])

    built = build_structured_citations([chunk_id], chunks)
    assert built[0]["document_name"] == "resume.pdf"
    assert built[0]["chunk_index"] == 4


def test_system_prompt_instructs_direct_answer_and_citations() -> None:
    from app.rag.prompt import build_rag_messages
    from app.rag.retriever import RetrievedChunk

    chunks = [
        RetrievedChunk(
            chunk_id="6b2763bf3090afb7dab9f18a",
            document_id="6b2763bf3090afb7dab9f100",
            filename="resume.pdf",
            page=None,
            chunk_index=4,
            content="Ajith Kumar is an AI Engineer.",
            dense_rank=1,
            bm25_rank=1,
            fused_score=0.032,
        )
    ]
    msgs = build_rag_messages(question="Who is Ajith?", chunks=chunks, config=PipelineConfig())
    sys_msg = msgs[0].content.lower()
    assert "based on the provided context" in sys_msg
    assert "answer directly" in sys_msg
    assert "chunk" in sys_msg
