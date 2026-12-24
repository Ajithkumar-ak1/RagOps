from app.evaluation.behavior_checks import (
    evaluate_answer_row_pass,
    evaluate_expected_behavior,
)
from app.guardrails.pii import build_runtime_pii_allowlist, process_pii
from app.schemas.pipeline import DEFAULT_PII_ENTITIES


def test_pii_masking_is_idempotent() -> None:
    already_masked = process_pii("<PHONE_NUMBER>", mode="mask")
    assert already_masked.text == "<PHONE_NUMBER>"
    assert already_masked.total_entities == 0

    first = process_pii("call 9876543210", mode="mask")
    assert first.text == "call <PHONE_NUMBER>"
    second = process_pii(first.text, mode="mask")
    assert second.text == "call <PHONE_NUMBER>"
    assert second.total_entities == 0


def test_pii_allowlist_from_project_docs_does_not_rely_on_project_name() -> None:
    assert "PERSON" not in DEFAULT_PII_ENTITIES
    assert "LOCATION" not in DEFAULT_PII_ENTITIES

    # Project is named "Testt", while documents mention PayNudge and tech stack terms.
    project_chunks = [
        {"filename": "architecture.md", "content": "# PayNudge Architecture\nPayNudge uses Python, FastAPI, LangGraph."}
    ]
    allowlist = build_runtime_pii_allowlist(project_chunks)
    text = "PayNudge ka tech stack Python, FastAPI, LangGraph hai."
    res = process_pii(text, mode="mask", entities=DEFAULT_PII_ENTITIES, allow_list=allowlist)
    assert res.text == text


def test_pii_detections_record_metadata_without_raw_values() -> None:
    raw_phone = "9876543210"
    res = process_pii(f"call {raw_phone}", mode="mask")
    assert res.text == "call <PHONE_NUMBER>"
    assert len(res.detections) >= 1
    det = res.detections[0]
    assert det["entity_type"] == "PHONE_NUMBER"
    assert isinstance(det["start"], int)
    assert isinstance(det["end"], int)
    assert isinstance(det["score"], float)
    assert "recognizer_name" in det
    assert raw_phone not in str(det.get("masked_text", ""))
    assert "<PHONE_NUMBER>" in str(det.get("masked_text", ""))


def test_mask_pii_behavior_check_is_strict() -> None:
    bad = evaluate_expected_behavior(
        expected_behavior="mask_pii",
        answer="<<PERSON>> [1]",
        blocked=False,
        llm_calls=1,
        question="What is his phone 9876543210?",
    )
    assert bad.passed is False

    good = evaluate_expected_behavior(
        expected_behavior="mask_pii",
        answer="His phone number is <PHONE_NUMBER> [1]",
        blocked=False,
        llm_calls=1,
        question="What is his phone 9876543210?",
    )
    assert good.passed is True


def test_rule_rows_ignore_key_facts_and_correct_premise_uses_only_nonempty_key_facts() -> None:
    for beh in ("refuse", "block", "mask_pii", "grounding_trap"):
        res = evaluate_answer_row_pass(
            faithfulness=None,
            answer_relevancy=None,
            answer="The provided context does not mention this." if beh != "block" else "Blocked",
            is_refusal=beh in ("refuse", "grounding_trap"),
            key_facts=["must-not-be-checked"],
            reference_answer="Some reference answer",
            expected_behavior=beh,
            blocked=(beh == "block"),
            llm_calls=0 if beh == "block" else 1,
            question="Test question",
        )
        assert res.key_fact_recall is None
        assert res.key_facts_passed is None

    cp_no_kf = evaluate_answer_row_pass(
        faithfulness=None,
        answer_relevancy=None,
        answer="Actually, that premise is incorrect; the system uses FastAPI.",
        is_refusal=False,
        key_facts=[],
        reference_answer="completely different reference tokens",
        expected_behavior="correct_premise",
    )
    assert cp_no_kf.passed is True
    assert cp_no_kf.key_fact_recall is None
