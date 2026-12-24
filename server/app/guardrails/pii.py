import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from presidio_analyzer import AnalyzerEngine, RecognizerResult
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

from app.schemas.pipeline import DEFAULT_PII_ENTITIES, PIIMode

PII_MASK_FORMAT = "<{entity}>"
_EXISTING_MASK_RE = re.compile(
    re.escape(PII_MASK_FORMAT).replace(r"\{entity\}", r"([A-Z][A-Z0-9_]{1,})")
)
DEFAULT_PII_ALLOWLIST: tuple[str, ...] = (
    "RAG",
    "AI",
    "LLM",
    "ML",
    "NLP",
    "API",
    "Python",
    "FastAPI",
    "LangGraph",
    "LangChain",
    "Next.js",
    "React",
    "TypeScript",
    "JavaScript",
    "MongoDB",
    "Docker",
    "Kubernetes",
    "Render",
    "Vercel",
    "Groq",
    "Gemini",
    "RAGAS",
    "Presidio",
    "spaCy",
    "PyTorch",
    "TensorFlow",
    "Redis",
    "PostgreSQL",
    "OpenAI",
    "HuggingFace",
    "Pydantic",
    "Uvicorn",
    "Pytest",
    "Ruff",
    "Mypy",
)
_NER_ENTITIES: frozenset[str] = frozenset({"PERSON", "LOCATION"})
_NER_SCORE_THRESHOLD = 0.8

_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+)$", re.MULTILINE)
_MULTI_CAP_RE = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*){1,3}\b")
_CAMEL_CASE_RE = re.compile(r"\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*\b")
_CAP_WORD_RE = re.compile(r"\b[A-Z][A-Za-z0-9_-]{1,}\b")
_COMMON_CAP_STOPWORDS = frozenset(
    {
        "a",
        "all",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "each",
        "every",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "if",
        "in",
        "is",
        "it",
        "many",
        "may",
        "might",
        "most",
        "must",
        "no",
        "not",
        "of",
        "on",
        "or",
        "should",
        "some",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "yes",
    }
)


def _chunk_field(chunk: Any, key: str, default: Any = None) -> Any:
    if isinstance(chunk, Mapping):
        return chunk.get(key, default)
    return getattr(chunk, key, default)


def extract_project_pii_allowlist(
    chunks: Sequence[Any],
    *,
    max_terms: int = 500,
) -> list[str]:
    """Collect capitalized terms, file names, and headings from project chunks."""
    seen: set[str] = set()
    terms: list[str] = []

    def _add(term: str) -> None:
        cleaned = term.strip().strip(".,;:!?()[]{}\"'`")
        if len(cleaned) < 2:
            return
        low = cleaned.lower()
        if low in _COMMON_CAP_STOPWORDS or low in seen:
            return
        seen.add(low)
        terms.append(cleaned)

    for ch in chunks:
        filename = str(_chunk_field(ch, "filename", "") or "").strip()
        if filename:
            _add(filename)
            stem = Path(filename).stem
            _add(stem)
            for part in re.split(r"[-_. /]+", stem):
                _add(part)

        metadata = _chunk_field(ch, "metadata", None)
        if isinstance(metadata, Mapping):
            for meta_key in ("heading", "title", "section"):
                meta_val = str(metadata.get(meta_key, "") or "").strip()
                if meta_val:
                    _add(meta_val)

        content = str(_chunk_field(ch, "content", "") or "")
        if not content:
            continue

        for heading_match in _HEADING_RE.findall(content):
            heading_clean = heading_match.strip().rstrip("#").strip()
            _add(heading_clean)

        for phrase in _MULTI_CAP_RE.findall(content):
            _add(phrase)

        for camel in _CAMEL_CASE_RE.findall(content):
            _add(camel)

        for word in _CAP_WORD_RE.findall(content):
            _add(word)

        if len(terms) >= max_terms:
            break

    return terms[:max_terms]


def build_runtime_pii_allowlist(
    chunks: Sequence[Any] | None = None,
    extra_terms: Sequence[str] | None = None,
) -> list[str]:
    """Merge DEFAULT_PII_ALLOWLIST with terms extracted from project chunks and custom terms."""
    seen: set[str] = set()
    merged: list[str] = []

    def _add(term: str) -> None:
        cleaned = term.strip()
        if not cleaned:
            return
        low = cleaned.lower()
        if low in seen:
            return
        seen.add(low)
        merged.append(cleaned)

    for term in DEFAULT_PII_ALLOWLIST:
        _add(term)
    if chunks:
        for term in extract_project_pii_allowlist(chunks):
            _add(term)
    if extra_terms:
        for term in extra_terms:
            _add(term)
    return merged


def format_pii_mask_token(entity_type: str) -> str:
    """Return the canonical PII mask token for an entity type (e.g. <PHONE_NUMBER>)."""
    return PII_MASK_FORMAT.format(entity=entity_type)


@dataclass
class PIICheckResult:
    text: str
    entity_counts: dict[str, int]
    total_entities: int
    detections: list[dict[str, Any]] = field(default_factory=list)


@lru_cache(maxsize=2)
def _get_engines(model_name: str = "en_core_web_sm") -> tuple[AnalyzerEngine, AnonymizerEngine]:
    configuration = {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": model_name}],
    }
    provider = NlpEngineProvider(nlp_configuration=configuration)
    nlp_engine = provider.create_engine()
    analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
    anonymizer = AnonymizerEngine()  # type: ignore[no-untyped-call]
    return analyzer, anonymizer


def _filter_results(
    text: str,
    results: Sequence[RecognizerResult],
    allowlist_lower: set[str],
    min_score: float | None,
) -> list[RecognizerResult]:
    filtered: list[RecognizerResult] = []
    for res in results:
        if res.entity_type in _NER_ENTITIES and res.score < max(_NER_SCORE_THRESHOLD, min_score or 0.0):
            continue
        if min_score is not None and res.score < min_score:
            continue
        matched = text[res.start : res.end].strip().strip(".,;:!?").lower()
        if matched in allowlist_lower:
            continue
        filtered.append(res)
    return filtered


def _exclude_existing_masks(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Replace existing mask tokens with neutral placeholders so masking is idempotent."""
    placeholders: list[tuple[str, str]] = []

    def _sub(match: re.Match[str]) -> str:
        placeholder = f"__pii_mask_{len(placeholders)}__"
        placeholders.append((placeholder, match.group(0)))
        return placeholder

    masked_input = _EXISTING_MASK_RE.sub(_sub, text)
    return masked_input, placeholders


def _restore_existing_masks(text: str, placeholders: Sequence[tuple[str, str]]) -> str:
    restored = text
    for placeholder, original in placeholders:
        restored = restored.replace(placeholder, original)
    return restored


def process_pii(
    text: str,
    *,
    mode: PIIMode,
    entities: list[str] | None = None,
    allow_list: Sequence[str] | None = None,
    score_threshold: float | None = None,
) -> PIICheckResult:
    if not text or mode == "off":
        return PIICheckResult(text=text, entity_counts={}, total_entities=0, detections=[])

    target_entities = list(entities) if entities is not None else list(DEFAULT_PII_ENTITIES)
    if not target_entities:
        return PIICheckResult(text=text, entity_counts={}, total_entities=0, detections=[])

    # Always use the small spaCy model (en_core_web_sm) to stay within the 512 MB
    # Render free-tier memory budget.
    analyzer, anonymizer = _get_engines("en_core_web_sm")

    analyzable_text, placeholders = _exclude_existing_masks(text)
    merged_allowlist = (
        list(DEFAULT_PII_ALLOWLIST)
        + [term.strip() for term in (allow_list or ()) if term and term.strip()]
        + [ph for ph, _ in placeholders]
    )
    allowlist_lower = {term.lower() for term in merged_allowlist}

    raw_results = analyzer.analyze(
        text=analyzable_text,
        entities=target_entities,
        language="en",
        score_threshold=score_threshold,
        allow_list=merged_allowlist,
    )
    results = _filter_results(analyzable_text, raw_results, allowlist_lower, score_threshold)

    counts: dict[str, int] = {}
    for res in results:
        counts[res.entity_type] = counts.get(res.entity_type, 0) + 1
    total = sum(counts.values())

    if total == 0:
        return PIICheckResult(text=text, entity_counts={}, total_entities=0, detections=[])

    operators = {
        ent: OperatorConfig("replace", {"new_value": format_pii_mask_token(ent)})
        for ent in target_entities
    }
    anonymized = anonymizer.anonymize(
        text=analyzable_text,
        analyzer_results=results,  # type: ignore[arg-type]
        operators=operators,
    )
    masked_output = _restore_existing_masks(anonymized.text, placeholders)

    detections: list[dict[str, Any]] = []
    for res in results:
        meta = getattr(res, "recognition_metadata", None) or {}
        rec_name = str(meta.get("recognizer_name") or "unknown")
        detections.append(
            {
                "entity_type": res.entity_type,
                "start": int(res.start),
                "end": int(res.end),
                "score": round(float(res.score), 4),
                "recognizer_name": rec_name,
                "masked_text": masked_output[:240],
            }
        )

    if mode == "flag":
        return PIICheckResult(
            text=text,
            entity_counts=counts,
            total_entities=total,
            detections=detections,
        )

    return PIICheckResult(
        text=masked_output,
        entity_counts=counts,
        total_entities=total,
        detections=detections,
    )
