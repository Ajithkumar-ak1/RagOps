import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from app.evaluation.behavior_checks import is_refusal_answer
from app.guardrails.pii import PIICheckResult, process_pii
from app.schemas.pipeline import PIIMode

if TYPE_CHECKING:
    from app.rag.retriever import RetrievedChunk

_CITATION_GROUP_RE = re.compile(r"\[([A-Za-z0-9_,\s-]{4,256})\]")
_SINGLE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_NUMERIC_MARKER_RE = re.compile(r"\[(\d+)\]")
_RAW_OBJECTID_RE = re.compile(r"\b[a-f0-9]{24}\b")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)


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


def strip_all_citation_markers(text: str) -> str:
    """Remove all [n] and [chunk_id] citation markers and clean up spacing/punctuation."""
    cleaned = _NUMERIC_MARKER_RE.sub("", text)
    cleaned = _CITATION_GROUP_RE.sub(
        lambda m: ""
        if all(_SINGLE_ID_RE.match(p.strip()) for p in m.group(1).split(",") if p.strip())
        else m.group(0),
        cleaned,
    )
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned).strip()
    return cleaned


def filter_citations_by_support(
    answer: str,
    citations: list[dict[str, Any]],
    supported_chunk_ids: set[str] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Drop markers for chunks not relied on by extracted statements, renumbering kept markers."""
    if supported_chunk_ids is None or not citations:
        return answer, citations

    index_map: dict[int, int] = {}
    kept_citations: list[dict[str, Any]] = []
    for old_idx, cit in enumerate(citations, start=1):
        cid = str(cit.get("chunk_id", ""))
        if cid in supported_chunk_ids:
            new_idx = len(kept_citations) + 1
            index_map[old_idx] = new_idx
            kept_citations.append(cit)

    def _replace_num(match: re.Match[str]) -> str:
        old_num = int(match.group(1))
        if old_num in index_map:
            return f"[{index_map[old_num]}]"
        return ""

    updated = _NUMERIC_MARKER_RE.sub(_replace_num, answer)
    updated = re.sub(r"[ \t]{2,}", " ", updated)
    updated = re.sub(r"\s+([.,;:!?])", r"\1", updated).strip()
    return updated, kept_citations


def infer_supported_chunk_ids(
    citations: Sequence[dict[str, Any]],
    chunks: Sequence[str],
    supported_statements: Sequence[str] | None,
) -> set[str] | None:
    """Match supported faithfulness statements against cited chunks when available."""
    if supported_statements is None or not citations or not chunks:
        return None
    if not supported_statements:
        return None

    stmt_token_sets = [
        {t for t in _WORD_RE.findall(s.lower()) if t not in _STOPWORDS and len(t) > 2}
        for s in supported_statements
    ]
    stmt_token_sets = [ts for ts in stmt_token_sets if ts]
    if not stmt_token_sets:
        return None

    supported_ids: set[str] = set()
    for cit, chunk_text in zip(citations, chunks, strict=False):
        cid = str(cit.get("chunk_id", ""))
        if not cid:
            continue
        chunk_tokens = {
            t for t in _WORD_RE.findall((chunk_text or "").lower()) if t not in _STOPWORDS and len(t) > 2
        }
        if not chunk_tokens:
            continue
        for st_toks in stmt_token_sets:
            overlap = len(st_toks & chunk_tokens)
            if overlap >= 2 or (len(st_toks) <= 3 and overlap >= 1):
                supported_ids.add(cid)
                break

    # If no cited chunk matched (e.g. heavy paraphrasing), keep current behavior
    if not supported_ids:
        return None
    return supported_ids


def apply_citations_and_pii(
    *,
    raw_answer: str,
    chunks: Sequence["RetrievedChunk"],
    pii_mode: PIIMode,
    pii_entities: list[str] | None = None,
    allow_list: Sequence[str] | None = None,
    supported_chunk_ids: set[str] | None = None,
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
    rendered = re.sub(r"\s+([.,;:!?])", r"\1", rendered).strip()

    if is_refusal_answer(rendered):
        rendered = strip_all_citation_markers(rendered)
        return CitationPipelineOutput(
            answer=rendered,
            citations=[],
            valid_citation_ids=[],
            stripped_citations=cit_res.stripped_citations + cit_res.valid_citations,
            pii_result=pii_res,
        )

    structured = build_structured_citations(cit_res.valid_citations, chunks)
    rendered, structured = filter_citations_by_support(
        rendered, structured, supported_chunk_ids=supported_chunk_ids
    )
    kept_ids = [str(c["chunk_id"]) for c in structured]
    return CitationPipelineOutput(
        answer=rendered,
        citations=structured,
        valid_citation_ids=kept_ids,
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
