from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from presidio_analyzer import AnalyzerEngine, RecognizerResult
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

from app.schemas.pipeline import DEFAULT_PII_ENTITIES, PIIMode

DEFAULT_PII_ALLOWLIST: tuple[str, ...] = ("RAG", "AI", "LLM", "ML", "NLP", "API")
_NER_ENTITIES: frozenset[str] = frozenset({"PERSON", "LOCATION"})
_NER_SCORE_THRESHOLD = 0.8


@dataclass
class PIICheckResult:
    text: str
    entity_counts: dict[str, int]
    total_entities: int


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
        matched = text[res.start : res.end].strip().lower()
        if matched in allowlist_lower:
            continue
        filtered.append(res)
    return filtered


def process_pii(
    text: str,
    *,
    mode: PIIMode,
    entities: list[str] | None = None,
    allow_list: Sequence[str] | None = None,
    score_threshold: float | None = None,
) -> PIICheckResult:
    if not text or mode == "off":
        return PIICheckResult(text=text, entity_counts={}, total_entities=0)

    target_entities = list(entities) if entities is not None else list(DEFAULT_PII_ENTITIES)
    if not target_entities:
        return PIICheckResult(text=text, entity_counts={}, total_entities=0)

    use_lg = any(ent in _NER_ENTITIES for ent in target_entities)
    model_name = "en_core_web_lg" if use_lg else "en_core_web_sm"
    analyzer, anonymizer = _get_engines(model_name)

    merged_allowlist = list(DEFAULT_PII_ALLOWLIST) + [
        term.strip() for term in (allow_list or ()) if term and term.strip()
    ]
    allowlist_lower = {term.lower() for term in merged_allowlist}

    raw_results = analyzer.analyze(
        text=text,
        entities=target_entities,
        language="en",
        score_threshold=score_threshold,
        allow_list=merged_allowlist,
    )
    results = _filter_results(text, raw_results, allowlist_lower, score_threshold)

    counts: dict[str, int] = {}
    for res in results:
        counts[res.entity_type] = counts.get(res.entity_type, 0) + 1
    total = sum(counts.values())

    if mode == "flag" or total == 0:
        return PIICheckResult(text=text, entity_counts=counts, total_entities=total)

    operators = {
        ent: OperatorConfig("replace", {"new_value": f"<{ent}>"})
        for ent in target_entities
    }
    anonymized = anonymizer.anonymize(
        text=text,
        analyzer_results=results,  # type: ignore[arg-type]
        operators=operators,
    )
    return PIICheckResult(
        text=anonymized.text,
        entity_counts=counts,
        total_entities=total,
    )
