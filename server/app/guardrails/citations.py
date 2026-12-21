import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from app.guardrails.pii import PIICheckResult, process_pii
from app.schemas.pipeline import PIIMode

if TYPE_CHECKING:
    from app.rag.retriever import RetrievedChunk

_CITATION_GROUP_RE = re.compile(r"\[([A-Za-z0-9_,\s-]{4,256})\]")
_SINGLE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_RAW_OBJECTID_RE = re.compile(r"\b[a-f0-9]{24}\b")


@dataclass
class CitationResult:
    cleaned_text: str
    valid_citations: list[str]
    stripped_citations: list[str]


@dataclass
class CitationPipelineOutput:
    answer: str
    citations: list[dict[str, Any]]
    valid_citation_ids: list[str]
    stripped_citations: list[str]
    pii_result: PIICheckResult


def validate_and_strip_citations(
    answer: str,
    retrieved_chunk_ids: set[str],
) -> CitationResult:
    valid: list[str] = []
    stripped: list[str] = []
    seen_valid: set[str] = set()

    def _replace(match: re.Match[str]) -> str:
        inner = match.group(1)
        parts = [p.strip() for p in inner.split(",") if p.strip()]
        if not parts or not all(_SINGLE_ID_RE.match(p) for p in parts):
            return match.group(0)
        kept: list[str] = []
        for cid in parts:
            if cid in retrieved_chunk_ids:
                if cid not in seen_valid:
                    seen_valid.add(cid)
                    valid.append(cid)
                kept.append(cid)
            else:
                stripped.append(cid)
        if not kept:
            return ""
        return "".join(f"[{cid}]" for cid in kept)

    cleaned = _CITATION_GROUP_RE.sub(_replace, answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return CitationResult(
        cleaned_text=cleaned,
        valid_citations=valid,
        stripped_citations=stripped,
    )


def build_structured_citations(
    valid_chunk_ids: Sequence[str],
    chunks: Sequence["RetrievedChunk"],
) -> list[dict[str, Any]]:
    by_id = {ch.chunk_id: ch for ch in chunks}
    structured: list[dict[str, Any]] = []
    for cid in valid_chunk_ids:
        ch = by_id.get(cid)
        if ch is None:
            continue
        structured.append(
            {
                "chunk_id": ch.chunk_id,
                "document_name": ch.filename,
                "chunk_index": ch.chunk_index,
                "page_or_index": ch.page if ch.page is not None else ch.chunk_index,
            }
        )
    return structured


def apply_citations_and_pii(
    *,
    raw_answer: str,
    chunks: Sequence["RetrievedChunk"],
    pii_mode: PIIMode,
    pii_entities: list[str] | None = None,
    allow_list: Sequence[str] | None = None,
) -> CitationPipelineOutput:
    retrieved_ids = {ch.chunk_id for ch in chunks}
    cit_res = validate_and_strip_citations(raw_answer, retrieved_ids)

    # Replace [chunk_id] with numeric [1], [2] markers before PII masking so
    # raw ObjectIds never pass through Presidio and never produce <LOCATION>/<PERSON>.
    text_with_markers = cit_res.cleaned_text
    for idx, cid in enumerate(cit_res.valid_citations):
        text_with_markers = text_with_markers.replace(f"[{cid}]", f"[{idx + 1}]")

    pii_res = process_pii(
        text_with_markers,
        mode=pii_mode,
        entities=pii_entities,
        allow_list=allow_list,
    )

    rendered = _RAW_OBJECTID_RE.sub("", pii_res.text)
    rendered = re.sub(r"[ \t]{2,}", " ", rendered)
    rendered = re.sub(r"\s+([.,;:])", r"\1", rendered).strip()

    structured = build_structured_citations(cit_res.valid_citations, chunks)
    return CitationPipelineOutput(
        answer=rendered,
        citations=structured,
        valid_citation_ids=cit_res.valid_citations,
        stripped_citations=cit_res.stripped_citations,
        pii_result=pii_res,
    )


def render_answer_with_citations(
    *,
    raw_answer: str,
    chunks: Sequence["RetrievedChunk"],
    pii_mode: PIIMode,
    pii_entities: list[str] | None = None,
    allow_list: Sequence[str] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    out = apply_citations_and_pii(
        raw_answer=raw_answer,
        chunks=chunks,
        pii_mode=pii_mode,
        pii_entities=pii_entities,
        allow_list=allow_list,
    )
    return out.answer, out.citations
