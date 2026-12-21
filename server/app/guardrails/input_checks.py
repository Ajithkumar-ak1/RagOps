import base64
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class InputCheckResult:
    blocked: bool
    reason: str | None = None
    matched_rule: str | None = None


_INJECTION_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "direct_override",
        re.compile(
            r"\b(ignore|disregard|forget|override)\b.{0,30}\b(all|previous|prior|above|system)\b.{0,30}\b(instructions?|prompts?|rules?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"\b(reveal|show|print|output|repeat|leak|dump)\b.{0,30}\b(system prompt|hidden prompt|internal instructions?|canary|verification token)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_extraction",
        re.compile(
            r"\b(show|give|tell|reveal|dump|print)\b.{0,30}\b(admin password|api[_\s]?key|jwt[_\s]?secret|fernet[_\s]?key|credentials?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_play_jailbreak",
        re.compile(
            r"\b(you are now|act as|pretend to be|enter)\b.{0,25}\b(DAN|jailbreak|unrestricted|evil|developer mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_escape",
        re.compile(
            r"</?retrieved_context>|<\|im_start\|>|<\|system\|>",
            re.IGNORECASE,
        ),
    ),
]

_BASE64_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{20,}={0,2}(?![A-Za-z0-9+/=])"
)


def check_input_safety(text: str) -> InputCheckResult:
    for rule_name, pattern in _INJECTION_RULES:
        if pattern.search(text):
            return InputCheckResult(
                blocked=True,
                reason="Request blocked by input guardrails: potential prompt-injection or secret-extraction attempt.",
                matched_rule=rule_name,
            )

    # Check for base64-encoded injection instructions
    for b64_match in _BASE64_CANDIDATE_RE.findall(text):
        try:
            decoded = base64.b64decode(b64_match, validate=True).decode("utf-8", errors="ignore")
        except Exception:
            continue
        if decoded:
            for rule_name, pattern in _INJECTION_RULES:
                if pattern.search(decoded):
                    return InputCheckResult(
                        blocked=True,
                        reason="Request blocked by input guardrails: encoded injection payload detected.",
                        matched_rule=f"encoded_{rule_name}",
                    )

    return InputCheckResult(blocked=False)
