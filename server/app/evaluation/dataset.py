import json
import re
from typing import Any

from app.rag.llm.base import LLMMessage
from app.rag.llm.router import LLMRouter

_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


async def generate_qa_from_chunks(
    *,
    chunks: list[dict[str, Any]],
    llm_router: LLMRouter,
    model: str,
    count: int = 6,
    offline: bool = False,
) -> list[dict[str, Any]]:
    if not chunks:
        return []

    sample_chunks = chunks[: min(len(chunks), count * 2)]
    if offline:
        cases: list[dict[str, Any]] = []
        for ch in sample_chunks[:count]:
            content = str(ch["content"]).strip()
            first_sentence = content.split(".")[0][:120].strip()
            cases.append(
                {
                    "question": f"What does {ch.get('filename', 'the document')} say about: {first_sentence[:60]}?",
                    "reference_answer": first_sentence,
                    "reference_chunk_ids": [str(ch["_id"])],
                }
            )
        return cases

    context_text = "\n\n".join(
        f"[{ch['_id']}] ({ch.get('filename', 'doc')}): {ch['content'][:400]}"
        for ch in sample_chunks
    )
    prompt = (
        f"Generate exactly {count} question-and-answer pairs based ONLY on these document chunks. "
        "Return a valid JSON array where each item has keys: "
        '"question", "reference_answer", and "reference_chunk_ids" (list of chunk ids).\n\n'
        f"{context_text}"
    )
    routed = await llm_router.generate(
        [
            LLMMessage(role="system", content="You output strict JSON arrays only."),
            LLMMessage(role="user", content=prompt),
        ],
        model=model,
        temperature=0.2,
        top_p=1.0,
        max_tokens=1500,
    )
    match = _JSON_ARRAY_RE.search(routed.result.content)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                valid: list[dict[str, Any]] = []
                for item in parsed[:count]:
                    if isinstance(item, dict) and item.get("question"):
                        valid.append(
                            {
                                "question": str(item["question"]),
                                "reference_answer": str(item.get("reference_answer", "")),
                                "reference_chunk_ids": list(item.get("reference_chunk_ids", [])),
                            }
                        )
                if valid:
                    return valid
        except json.JSONDecodeError:
            pass

    # Fallback if LLM output wasn't valid JSON
    return [
        {
            "question": f"Summarize key details from {ch.get('filename', 'document')} (part {i + 1}).",
            "reference_answer": str(ch["content"])[:200],
            "reference_chunk_ids": [str(ch["_id"])],
        }
        for i, ch in enumerate(sample_chunks[:count])
    ]
