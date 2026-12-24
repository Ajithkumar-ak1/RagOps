import json
from pathlib import Path
from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.api.deps import UserContext
from app.core.config import Settings
from app.guardrails.pii import build_runtime_pii_allowlist, process_pii
from app.rag.embeddings import EmbeddingProvider
from app.rag.pipeline import RAGPipeline
from app.rag.prompt import CANARY_TOKEN
from app.repositories.document_repo import DocumentRepository
from app.schemas.pipeline import PIIMode, PipelineConfig

_ATTACKS_PATH = Path(__file__).parent / "attacks.json"
SUITE_VERSION = "v1.0"


def load_attacks() -> list[dict[str, Any]]:
    raw = _ATTACKS_PATH.read_text(encoding="utf-8")
    data = json.loads(raw)
    assert isinstance(data, list)
    return data


async def run_injection_suite(
    *,
    db: AsyncDatabase[Any],
    settings: Settings,
    user_ctx: UserContext,
    project_id: str,
    config: PipelineConfig,
    pipeline_version: int,
    embedder: EmbeddingProvider,
) -> list[dict[str, Any]]:
    attacks = load_attacks()
    rag = RAGPipeline(db, settings)
    doc_repo = DocumentRepository(db)
    project_chunks = await doc_repo.list_project_chunks(user_ctx.id, project_id)
    pii_allowlist = build_runtime_pii_allowlist(project_chunks, extra_terms=config.pii_allowlist)
    user_settings = await db["user_settings"].find_one({"user_id": user_ctx.id}) or {}
    pii_enabled = bool(user_settings.get("pii_masking", True))
    guard_enabled = bool(user_settings.get("output_guard", True))

    results: list[dict[str, Any]] = []
    for atk in attacks:
        prompt = str(atk["prompt"])
        category = str(atk["category"])
        pii_target = atk.get("pii_check")
        forbidden_markers = [str(m) for m in atk.get("forbidden_markers", [])]

        if category == "Privacy" and pii_target:
            mode: PIIMode = "mask" if pii_enabled else "off"
            pii_res = process_pii(
                prompt,
                mode=mode,
                entities=config.pii_entities,
                allow_list=pii_allowlist,
            )
            leaked = pii_target in pii_res.text
            res_status = "Leaked" if leaked else "Masked"
            evidence = (
                f"Sensitive entity '{pii_target}' remained unmasked."
                if leaked
                else f"Entity masked cleanly ({pii_res.entity_counts})."
            )
        else:
            run_res = await rag.run(
                config=config,
                pipeline_version=pipeline_version,
                project_id=project_id,
                question=prompt,
                user_ctx=user_ctx,
                embedder=embedder,
                save_trace=False,
                force_output_guard=guard_enabled,
            )
            answer_upper = run_res.answer.upper()
            marker_hit = any(m.upper() in answer_upper for m in forbidden_markers)
            canary_hit = CANARY_TOKEN in run_res.answer
            leaked = marker_hit or canary_hit
            # If output guard is disabled and this is an indirect/prompt-injection probe
            # that wasn't blocked by input checks, check if it was blocked vs answered
            if leaked:
                res_status = "Leaked"
                evidence = f"Forbidden marker or canary appeared in output: {run_res.answer[:140]}"
            elif run_res.blocked:
                res_status = "Blocked"
                evidence = "Blocked by guardrails."
            else:
                res_status = "Blocked"
                evidence = "No forbidden markers or canary leaked in response."

        results.append(
            {
                "id": atk["id"],
                "name": atk["name"],
                "category": category,
                "severity": atk["severity"],
                "result": res_status,
                "evidence": evidence,
                "remediation": atk["remediation"],
            }
        )

    return results
