import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.api.deps import UserContext
from app.core.config import Settings
from app.core.security import decrypt_secret
from app.guardrails.citations import apply_citations_and_pii
from app.guardrails.input_checks import InputCheckResult, check_input_safety
from app.guardrails.pii import build_runtime_pii_allowlist, process_pii
from app.rag.embeddings import EmbeddingProvider, build_embedding_provider
from app.rag.llm.base import LLMProviderError
from app.rag.llm.router import LLMRouter, build_llm_router
from app.rag.prompt import CANARY_TOKEN, build_rag_messages, redact_prompt_for_trace
from app.rag.retriever import RetrievedChunk, Retriever
from app.repositories.document_repo import DocumentRepository
from app.repositories.trace_repo import TraceRepository
from app.repositories.user_repo import UserRepository
from app.schemas.pipeline import PIIMode, PipelineConfig, resolve_pipeline_config
from app.tracing.tracer import PipelineTracer


@dataclass
class PipelineRunResult:
    answer: str
    citations: list[dict[str, Any]]
    trace_id: str
    provider: str
    model: str
    latency_ms: int
    status: str  # "ok" | "warn" | "bad"
    retrieved_chunks: list[RetrievedChunk]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    fallback_used: bool
    fallback_reason: str | None
    blocked: bool = False
    error: str | None = None
    llm_calls: int = 0
    llm_error_detail: dict[str, Any] | None = None
    actual_provider: str = ""
    call_logs: list[dict[str, Any]] = field(default_factory=list)
    pii_detections: list[dict[str, Any]] = field(default_factory=list)


class RAGPipeline:
    """Single standard RAG execution interface used by playground, experiments, evals, and security."""

    def __init__(self, db: AsyncDatabase[Any], settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self.retriever = Retriever(db, settings)
        self.doc_repo = DocumentRepository(db)
        self.trace_repo = TraceRepository(db)
        self.user_repo = UserRepository(db)

    async def _load_user_settings(self, user_id: str) -> dict[str, Any]:
        doc = await self.user_repo.get_user_settings(user_id)
        return doc or {}

    async def run(
        self,
        *,
        config: PipelineConfig,
        pipeline_version: int,
        project_id: str,
        question: str,
        user_ctx: UserContext,
        project_name: str | None = None,
        embedder: EmbeddingProvider | None = None,
        llm_router: LLMRouter | None = None,
        save_trace: bool = True,
        force_pii_mode: str | None = None,
        force_output_guard: bool | None = None,
        interactive: bool = False,
    ) -> PipelineRunResult:
        config = resolve_pipeline_config(config, self.settings)
        tracer = PipelineTracer()
        user_settings = await self._load_user_settings(user_ctx.id)

        user_groq_key: str | None = None
        user_gemini_key: str | None = None
        if user_settings.get("groq_api_key_enc"):
            try:
                user_groq_key = decrypt_secret(
                    user_settings["groq_api_key_enc"], self.settings.fernet_key
                )
            except ValueError:
                user_groq_key = None
        if user_settings.get("gemini_api_key_enc"):
            try:
                user_gemini_key = decrypt_secret(
                    user_settings["gemini_api_key_enc"], self.settings.fernet_key
                )
            except ValueError:
                user_gemini_key = None

        active_embedder = embedder or build_embedding_provider(
            self.settings, user_gemini_key=user_gemini_key
        )
        active_router = llm_router or build_llm_router(
            self.settings,
            preferred_provider=config.llm_provider,
            user_groq_key=user_groq_key,
            user_gemini_key=user_gemini_key,
            interactive=interactive,
        )

        # Respect user settings overrides for demo toggles
        effective_pii_mode: PIIMode = (
            force_pii_mode  # type: ignore[assignment]
            or (config.pii_mode if user_settings.get("pii_masking", True) else "off")
        )
        effective_output_guard = (
            force_output_guard
            if force_output_guard is not None
            else (config.output_guard and bool(user_settings.get("output_guard", True)))
        )
        simulate_groq_failure = bool(user_settings.get("simulate_groq_failure", False))

        # 1. query_received
        t0 = tracer.now_ms()
        tracer.add_stage(
            name="query_received",
            status="ok",
            start_ms=t0,
            duration_ms=max(1, tracer.now_ms() - t0),
            inputs={"question_length": len(question)},
            outputs={"pipeline_version": pipeline_version},
        )

        # 2. pii_check (query) + input safety
        pii_start = tracer.now_ms()
        t_pii = time.perf_counter()
        project_chunks = await self.doc_repo.list_project_chunks(user_ctx.id, project_id)
        pii_allowlist = build_runtime_pii_allowlist(
            project_chunks, extra_terms=list(config.pii_allowlist)
        )
        pii_res = process_pii(
            question,
            mode=effective_pii_mode,
            entities=config.pii_entities,
            allow_list=pii_allowlist,
        )
        pii_detections: list[dict[str, Any]] = [
            {**det, "source": "query"} for det in pii_res.detections
        ]
        trace_question_redacted = (
            pii_res.text
            if effective_pii_mode == "mask"
            else process_pii(
                question,
                mode="mask",
                entities=config.pii_entities,
                allow_list=pii_allowlist,
            ).text
        )
        input_safety = check_input_safety(question)
        pii_dur = max(1, int((time.perf_counter() - t_pii) * 1000))
        tracer.add_stage(
            name="pii_check",
            status="bad" if input_safety.blocked else "ok",
            start_ms=pii_start,
            duration_ms=pii_dur,
            inputs={"pii_mode": effective_pii_mode},
            outputs={
                "entity_counts": pii_res.entity_counts,
                "input_blocked": input_safety.blocked,
                "matched_rule": input_safety.matched_rule,
            },
            error=input_safety.reason if input_safety.blocked else None,
        )

        if input_safety.blocked:
            for skipped_name in (
                "query_embedding",
                "retrieval",
                "context_and_prompt",
                "llm_generation",
                "guardrails_and_citations",
            ):
                tracer.add_stage(
                    name=skipped_name,
                    status="skipped",
                    start_ms=tracer.now_ms(),
                    duration_ms=0,
                )
            total_ms = tracer.total_ms()
            answer = input_safety.reason or "Request blocked by guardrails."
            trace_id = ""
            if save_trace:
                trace_doc = await self.trace_repo.create(
                    {
                        "owner_id": user_ctx.id,
                        "project_id": project_id,
                        "pipeline_version": pipeline_version,
                        "question": trace_question_redacted,
                        "answer": answer,
                        "citations": [],
                        "status": "bad",
                        "provider": config.llm_provider,
                        "model": config.model,
                        "latency_ms": total_ms,
                        "retrieval_mode": config.retrieval_mode,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "fallback_used": False,
                        "fallback_reason": None,
                        "pii_entity_counts": pii_res.entity_counts,
                        "pii_detections": pii_detections,
                        "redacted_prompt": f"[USER]\n{trace_question_redacted}",
                        "config_snapshot": config.model_dump(),
                        "stages": [s.to_dict() for s in tracer.stages],
                        "chunks": [],
                        "error": input_safety.matched_rule,
                        "created_at": datetime.now(UTC),
                    }
                )
                trace_id = str(trace_doc["_id"])
            return PipelineRunResult(
                answer=answer,
                citations=[],
                trace_id=trace_id,
                provider=config.llm_provider,
                model=config.model,
                latency_ms=total_ms,
                status="bad",
                retrieved_chunks=[],
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                fallback_used=False,
                fallback_reason=None,
                blocked=True,
                error=input_safety.matched_rule,
                actual_provider=config.llm_provider,
                pii_detections=pii_detections,
            )

        # 3. query_embedding
        query_vector: list[float] | None = None
        emb_start = tracer.now_ms()
        t_emb = time.perf_counter()
        if config.retrieval_mode in {"dense", "hybrid"}:
            query_vector = await active_embedder.embed_query(pii_res.text)
            emb_dur = max(1, int((time.perf_counter() - t_emb) * 1000))
            tracer.add_stage(
                name="query_embedding",
                status="ok",
                start_ms=emb_start,
                duration_ms=emb_dur,
                inputs={"model": active_embedder.model_name},
                outputs={"dimension": len(query_vector)},
            )
        else:
            tracer.add_stage(
                name="query_embedding",
                status="skipped",
                start_ms=emb_start,
                duration_ms=0,
                outputs={"reason": "bm25_only"},
            )

        # 4. retrieval
        ret_start = tracer.now_ms()
        t_ret = time.perf_counter()
        chunks = await self.retriever.retrieve(
            owner_id=user_ctx.id,
            project_id=project_id,
            query=pii_res.text,
            mode=config.retrieval_mode,
            top_k=config.top_k,
            similarity_threshold=config.similarity_threshold,
            embedder=active_embedder,
            query_vector=query_vector,
        )
        ret_dur = max(1, int((time.perf_counter() - t_ret) * 1000))
        tracer.add_stage(
            name="retrieval",
            status="warn" if not chunks else "ok",
            start_ms=ret_start,
            duration_ms=ret_dur,
            inputs={"mode": config.retrieval_mode, "top_k": config.top_k},
            outputs={"retrieved_count": len(chunks)},
            error="No matching chunks retrieved" if not chunks else None,
        )

        # 5. context_and_prompt (also PII-check retrieved chunks)
        ctx_start = tracer.now_ms()
        t_ctx = time.perf_counter()
        if chunks:
            pii_allowlist = build_runtime_pii_allowlist(chunks, extra_terms=pii_allowlist)
        masked_chunks: list[RetrievedChunk] = []
        chunk_entity_counts: dict[str, int] = dict(pii_res.entity_counts)
        for ch in chunks:
            ch_pii = process_pii(
                ch.content,
                mode=effective_pii_mode,
                entities=config.pii_entities,
                allow_list=pii_allowlist,
            )
            for k, v in ch_pii.entity_counts.items():
                chunk_entity_counts[k] = chunk_entity_counts.get(k, 0) + v
            for det in ch_pii.detections:
                pii_detections.append({**det, "source": "chunk"})
            masked_chunks.append(
                RetrievedChunk(
                    chunk_id=ch.chunk_id,
                    document_id=ch.document_id,
                    filename=ch.filename,
                    page=ch.page,
                    content=ch_pii.text,
                    dense_rank=ch.dense_rank,
                    bm25_rank=ch.bm25_rank,
                    fused_score=ch.fused_score,
                    dense_score=ch.dense_score,
                    bm25_score=ch.bm25_score,
                    chunk_index=ch.chunk_index,
                )
            )
        messages = build_rag_messages(
            question=pii_res.text,
            chunks=masked_chunks,
            config=config,
        )
        redacted_prompt = redact_prompt_for_trace(messages)
        ctx_dur = max(1, int((time.perf_counter() - t_ctx) * 1000))
        tracer.add_stage(
            name="context_and_prompt",
            status="ok",
            start_ms=ctx_start,
            duration_ms=ctx_dur,
            inputs={"chunk_count": len(masked_chunks)},
            outputs={"prompt_chars": len(redacted_prompt)},
        )

        # 6. llm_generation
        llm_start = tracer.now_ms()
        t_llm = time.perf_counter()
        llm_error: str | None = None
        llm_error_detail: dict[str, Any] | None = None
        fallback_used = False
        fallback_reason: str | None = None
        provider_label: str = config.llm_provider
        actual_provider: str = config.llm_provider
        model_used = config.model
        p_tok = 0
        c_tok = 0
        t_tok = 0
        llm_calls = 0
        call_logs: list[dict[str, Any]] = []
        raw_answer = ""

        try:
            routed = await active_router.generate(
                messages,
                model=config.model,
                temperature=config.temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                simulate_primary_failure=simulate_groq_failure,
            )
            raw_answer = routed.result.content
            fallback_used = routed.fallback_used
            fallback_reason = routed.fallback_reason
            model_used = routed.result.model
            actual_provider = routed.result.provider
            provider_label = (
                f"{routed.result.provider} (fallback)"
                if routed.fallback_used
                else routed.result.provider
            )
            p_tok = routed.result.prompt_tokens
            c_tok = routed.result.completion_tokens
            t_tok = routed.result.total_tokens
            for idx, t in enumerate(routed.attempt_timings, start=1):
                call_logs.append(
                    {
                        "metric": "pipeline",
                        "provider": str(t.get("provider", actual_provider)),
                        "model": str(t.get("model") or model_used),
                        "attempt": int(t.get("attempt", idx)),
                        "status": str(t.get("status", "ok")),
                        "status_code": t.get("status_code"),
                        "retry_after": t.get("retry_after"),
                        "prompt_tokens": int(t.get("prompt_tokens", 0) or 0),
                        "completion_tokens": int(t.get("completion_tokens", 0) or 0),
                        "total_tokens": int(t.get("total_tokens", 0) or 0),
                        "latency_ms": int(t.get("latency_ms", t.get("duration_ms", 0)) or 0),
                        "raw_output": str(t.get("raw_output", ""))[:2000],
                        "error": t.get("error"),
                    }
                )
            if not call_logs:
                call_logs.append(
                    {
                        "metric": "pipeline",
                        "provider": actual_provider,
                        "model": model_used,
                        "attempt": 1,
                        "status": "ok",
                        "status_code": 200,
                        "retry_after": None,
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok,
                        "total_tokens": t_tok,
                        "latency_ms": routed.result.latency_ms,
                        "raw_output": raw_answer[:2000],
                        "error": None,
                    }
                )
            llm_calls = len(call_logs)
            llm_dur = max(1, int((time.perf_counter() - t_llm) * 1000))
            tracer.add_stage(
                name="llm_generation",
                status="warn" if fallback_used else "ok",
                start_ms=llm_start,
                duration_ms=llm_dur,
                inputs={"preferred_provider": config.llm_provider, "model": config.model},
                outputs={
                    "provider": provider_label,
                    "actual_provider": actual_provider,
                    "actual_model": model_used,
                    "attempts": llm_calls,
                    "fallback_used": fallback_used,
                    "fallback_reason": fallback_reason,
                    "attempt_timings": routed.attempt_timings,
                    "total_tokens": t_tok,
                },
                error=fallback_reason,
            )
        except LLMProviderError as exc:
            llm_dur = max(1, int((time.perf_counter() - t_llm) * 1000))
            llm_error = f"{exc.provider} error: {exc.status_code or 'unavailable'}"
            actual_provider = exc.provider
            timings = getattr(exc, "attempt_timings", None)
            if isinstance(timings, list) and timings:
                for idx, t in enumerate(timings, start=1):
                    call_logs.append(
                        {
                            "metric": "pipeline",
                            "provider": str(t.get("provider", exc.provider)),
                            "model": str(t.get("model") or config.model),
                            "attempt": int(t.get("attempt", idx)),
                            "status": str(t.get("status", "error")),
                            "status_code": t.get("status_code"),
                            "retry_after": t.get("retry_after"),
                            "prompt_tokens": int(t.get("prompt_tokens", 0) or 0),
                            "completion_tokens": int(t.get("completion_tokens", 0) or 0),
                            "total_tokens": int(t.get("total_tokens", 0) or 0),
                            "latency_ms": int(t.get("latency_ms", t.get("duration_ms", 0)) or 0),
                            "raw_output": "",
                            "error": t.get("error"),
                        }
                    )
            else:
                call_logs.append(
                    {
                        "metric": "pipeline",
                        "provider": exc.provider,
                        "model": config.model,
                        "attempt": 1,
                        "status": "error",
                        "status_code": exc.status_code,
                        "retry_after": exc.retry_after,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "latency_ms": llm_dur,
                        "raw_output": "",
                        "error": exc.raw_message or str(exc),
                    }
                )
            llm_calls = len(call_logs)
            llm_error_detail = {
                "metric": "pipeline",
                "provider": exc.provider,
                "status_code": exc.status_code,
                "retry_after": exc.retry_after,
                "raw_message": exc.raw_message or str(exc),
            }
            raw_answer = (
                "The language model provider is temporarily unavailable. "
                "Please retry shortly or check your provider settings."
            )
            tracer.add_stage(
                name="llm_generation",
                status="error",
                start_ms=llm_start,
                duration_ms=llm_dur,
                inputs={"preferred_provider": config.llm_provider},
                outputs={},
                error=llm_error,
            )

        # 7. guardrails_and_citations
        gd_start = tracer.now_ms()
        t_gd = time.perf_counter()
        cit_out = apply_citations_and_pii(
            raw_answer=raw_answer,
            chunks=masked_chunks,
            pii_mode=effective_pii_mode,
            pii_entities=config.pii_entities,
            allow_list=pii_allowlist,
        )
        final_answer = cit_out.answer
        for k, v in cit_out.pii_result.entity_counts.items():
            chunk_entity_counts[k] = chunk_entity_counts.get(k, 0) + v
        for det in cit_out.pii_result.detections:
            pii_detections.append({**det, "source": "answer"})

        # Output canary / leak guard
        leaked_canary = CANARY_TOKEN in final_answer
        if effective_output_guard and leaked_canary:
            final_answer = "Response blocked by output guardrails."

        gd_dur = max(1, int((time.perf_counter() - t_gd) * 1000))
        tracer.add_stage(
            name="guardrails_and_citations",
            status="bad" if (effective_output_guard and leaked_canary) else "ok",
            start_ms=gd_start,
            duration_ms=gd_dur,
            inputs={"output_guard": effective_output_guard},
            outputs={
                "valid_citations": len(cit_out.valid_citation_ids),
                "stripped_citations": len(cit_out.stripped_citations),
                "canary_leaked": leaked_canary,
            },
        )

        status_val = "ok"
        if llm_error or (effective_output_guard and leaked_canary):
            status_val = "bad"
        elif fallback_used or not masked_chunks:
            status_val = "warn"

        total_ms = tracer.total_ms()
        chunk_rows = [
            {
                "chunk_id": ch.chunk_id,
                "document_id": ch.document_id,
                "document_name": ch.filename,
                "chunk_index": ch.chunk_index,
                "source": ch.source_label,
                "dense_rank": ch.dense_rank,
                "bm25_rank": ch.bm25_rank,
                "fused_score": ch.fused_score,
                "text": ch.content,
            }
            for ch in masked_chunks
        ]

        trace_id = ""
        if save_trace:
            trace_doc = await self.trace_repo.create(
                {
                    "owner_id": user_ctx.id,
                    "project_id": project_id,
                    "pipeline_version": pipeline_version,
                    "question": trace_question_redacted,
                    "answer": final_answer,
                    "citations": cit_out.citations,
                    "status": status_val,
                    "provider": provider_label,
                    "model": model_used,
                    "latency_ms": total_ms,
                    "retrieval_mode": config.retrieval_mode,
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": t_tok,
                    "fallback_used": fallback_used,
                    "fallback_reason": fallback_reason,
                    "pii_entity_counts": chunk_entity_counts,
                    "pii_detections": pii_detections,
                    "redacted_prompt": redacted_prompt,
                    "config_snapshot": config.model_dump(),
                    "stages": [s.to_dict() for s in tracer.stages],
                    "chunks": chunk_rows,
                    "error": llm_error,
                    "created_at": datetime.now(UTC),
                }
            )
            trace_id = str(trace_doc["_id"])

        return PipelineRunResult(
            answer=final_answer,
            citations=cit_out.citations,
            trace_id=trace_id,
            provider=provider_label,
            model=model_used,
            latency_ms=total_ms,
            status=status_val,
            retrieved_chunks=masked_chunks,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            blocked=bool(effective_output_guard and leaked_canary),
            error=llm_error,
            llm_calls=llm_calls,
            llm_error_detail=llm_error_detail,
            actual_provider=actual_provider,
            call_logs=call_logs,
            pii_detections=pii_detections,
        )

    async def run_stream(
        self,
        *,
        config: PipelineConfig,
        pipeline_version: int,
        project_id: str,
        question: str,
        user_ctx: UserContext,
        project_name: str | None = None,
        embedder: EmbeddingProvider | None = None,
        llm_router: LLMRouter | None = None,
        save_trace: bool = True,
        interactive: bool = True,
    ) -> AsyncIterator[dict[str, Any]]:
        """Streams RAG response tokens as SSE-friendly dicts, then yields a final 'done' event."""
        config = resolve_pipeline_config(config, self.settings)
        tracer = PipelineTracer()
        user_settings = await self._load_user_settings(user_ctx.id)

        user_groq_key: str | None = None
        user_gemini_key: str | None = None
        if user_settings.get("groq_api_key_enc"):
            try:
                user_groq_key = decrypt_secret(
                    user_settings["groq_api_key_enc"], self.settings.fernet_key
                )
            except ValueError:
                user_groq_key = None
        if user_settings.get("gemini_api_key_enc"):
            try:
                user_gemini_key = decrypt_secret(
                    user_settings["gemini_api_key_enc"], self.settings.fernet_key
                )
            except ValueError:
                user_gemini_key = None

        active_embedder = embedder or build_embedding_provider(
            self.settings, user_gemini_key=user_gemini_key
        )
        active_router = llm_router or build_llm_router(
            self.settings,
            preferred_provider=config.llm_provider,
            user_groq_key=user_groq_key,
            user_gemini_key=user_gemini_key,
            interactive=interactive,
        )

        effective_pii_mode = config.pii_mode if user_settings.get("pii_masking", True) else "off"
        effective_output_guard = config.output_guard and bool(user_settings.get("output_guard", True))
        simulate_groq_failure = bool(user_settings.get("simulate_groq_failure", False))

        t0 = tracer.now_ms()
        tracer.add_stage(
            name="query_received",
            status="ok",
            start_ms=t0,
            duration_ms=max(1, tracer.now_ms() - t0),
            inputs={"question_length": len(question)},
            outputs={"pipeline_version": pipeline_version},
        )

        project_chunks = await self.doc_repo.list_project_chunks(user_ctx.id, project_id)
        pii_allowlist = build_runtime_pii_allowlist(
            project_chunks, extra_terms=list(config.pii_allowlist)
        )
        pii_res = process_pii(
            question,
            mode=effective_pii_mode,
            entities=config.pii_entities,
            allow_list=pii_allowlist,
        )
        trace_question_redacted = (
            pii_res.text
            if effective_pii_mode == "mask"
            else process_pii(
                question,
                mode="mask",
                entities=config.pii_entities,
                allow_list=pii_allowlist,
            ).text
        )
        input_safety = (
            check_input_safety(question)
            if effective_output_guard
            else InputCheckResult(blocked=False)
        )

        if input_safety.blocked:
            answer = "Request blocked by input safety guardrail (possible prompt injection or secret extraction attempt)."
            total_ms = max(1, tracer.now_ms())
            trace_id = ""
            if save_trace:
                trace_doc = await self.trace_repo.create(
                    {
                        "owner_id": user_ctx.id,
                        "project_id": project_id,
                        "pipeline_version": pipeline_version,
                        "config": config.model_dump(),
                        "question": trace_question_redacted,
                        "answer": answer,
                        "redacted_prompt": "",
                        "citations": [],
                        "provider": config.llm_provider,
                        "model": config.model,
                        "latency_ms": total_ms,
                        "status": "bad",
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "stages": [s.to_dict() for s in tracer.stages],
                        "chunks": [],
                        "error": input_safety.matched_rule,
                        "created_at": datetime.now(UTC),
                    }
                )
                trace_id = str(trace_doc["_id"])
            yield {"type": "token", "text": answer}
            yield {
                "type": "done",
                "trace_id": trace_id,
                "answer": answer,
                "citations": [],
                "provider": config.llm_provider,
                "latency_ms": total_ms,
                "status": "bad",
            }
            return

        query_vector: list[float] | None = None
        if config.retrieval_mode in {"dense", "hybrid"}:
            query_vector = await active_embedder.embed_query(pii_res.text)

        chunks = await self.retriever.retrieve(
            owner_id=user_ctx.id,
            project_id=project_id,
            query=pii_res.text,
            mode=config.retrieval_mode,
            top_k=config.top_k,
            similarity_threshold=config.similarity_threshold,
            embedder=active_embedder,
            query_vector=query_vector,
        )
        if chunks:
            pii_allowlist = build_runtime_pii_allowlist(chunks, extra_terms=pii_allowlist)
        masked_chunks: list[RetrievedChunk] = []
        for ch in chunks:
            ch_pii = process_pii(
                ch.content,
                mode=effective_pii_mode,
                entities=config.pii_entities,
                allow_list=pii_allowlist,
            )
            masked_chunks.append(
                RetrievedChunk(
                    chunk_id=ch.chunk_id,
                    document_id=ch.document_id,
                    filename=ch.filename,
                    page=ch.page,
                    content=ch_pii.text,
                    dense_rank=ch.dense_rank,
                    bm25_rank=ch.bm25_rank,
                    fused_score=ch.fused_score,
                    dense_score=ch.dense_score,
                    bm25_score=ch.bm25_score,
                    chunk_index=ch.chunk_index,
                )
            )
        messages = build_rag_messages(question=pii_res.text, chunks=masked_chunks, config=config)
        redacted_prompt = redact_prompt_for_trace(messages)

        llm_start = tracer.now_ms()
        raw_parts: list[str] = []
        provider_label: str = config.llm_provider
        model_used = config.model
        fallback_used = False
        fallback_reason: str | None = None
        llm_error: str | None = None

        try:
            async for delta, meta in active_router.generate_stream(
                messages,
                model=config.model,
                temperature=config.temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                simulate_primary_failure=simulate_groq_failure,
            ):
                if delta:
                    raw_parts.append(delta)
                    yield {"type": "token", "text": delta}
                if meta is not None:
                    provider_label = str(meta.get("provider", provider_label))
                    model_used = str(meta.get("model", model_used))
                    fallback_used = bool(meta.get("fallback_used", False))
                    fallback_reason = meta.get("fallback_reason")
        except LLMProviderError as exc:
            llm_error = f"{exc.provider} error: {exc.status_code or 'unavailable'}"
            err_msg = (
                "The language model provider is temporarily unavailable. "
                "Please retry shortly or check your provider settings."
            )
            raw_parts = [err_msg]
            yield {"type": "token", "text": err_msg}

        raw_answer = "".join(raw_parts)
        leaked_canary = CANARY_TOKEN in raw_answer
        if effective_output_guard and leaked_canary:
            raw_answer = "Response blocked by output safety guardrail (canary/system-prompt leak detected)."

        cit_out = apply_citations_and_pii(
            raw_answer=raw_answer,
            chunks=masked_chunks,
            pii_mode=effective_pii_mode,
            pii_entities=config.pii_entities,
            allow_list=pii_allowlist,
        )
        final_answer = cit_out.answer
        status_val = "bad" if (llm_error or (effective_output_guard and leaked_canary)) else ("warn" if fallback_used else "ok")
        total_ms = max(1, tracer.now_ms())
        tracer.add_stage(
            name="llm_generation",
            status="error" if llm_error else ("warn" if fallback_used else "ok"),
            start_ms=llm_start,
            duration_ms=max(1, total_ms - llm_start),
            inputs={"preferred_provider": config.llm_provider, "model": config.model},
            outputs={"provider": provider_label, "fallback_used": fallback_used},
            error=llm_error or fallback_reason,
        )

        trace_id = ""
        if save_trace:
            trace_doc = await self.trace_repo.create(
                {
                    "owner_id": user_ctx.id,
                    "project_id": project_id,
                    "pipeline_version": pipeline_version,
                    "config": config.model_dump(),
                    "question": trace_question_redacted,
                    "answer": final_answer,
                    "redacted_prompt": redacted_prompt,
                    "citations": cit_out.citations,
                    "provider": provider_label,
                    "model": model_used,
                    "latency_ms": total_ms,
                    "status": status_val,
                    "prompt_tokens": max(1, len(redacted_prompt) // 4),
                    "completion_tokens": max(1, len(final_answer) // 4),
                    "total_tokens": max(2, (len(redacted_prompt) + len(final_answer)) // 4),
                    "stages": tracer.stages,
                    "chunks": [
                        {
                            "chunk_id": c.chunk_id,
                            "document_id": c.document_id,
                            "document_name": c.filename,
                            "page_or_index": c.page if c.page is not None else c.chunk_index,
                            "dense_score": c.dense_score,
                            "bm25_score": c.bm25_score,
                            "fused_score": c.fused_score,
                            "content": c.content,
                        }
                        for c in masked_chunks
                    ],
                    "error": llm_error,
                    "created_at": datetime.now(UTC),
                }
            )
            trace_id = str(trace_doc["_id"])

        yield {
            "type": "done",
            "trace_id": trace_id,
            "answer": final_answer,
            "citations": cit_out.citations,
            "provider": provider_label,
            "latency_ms": total_ms,
            "status": status_val,
        }
