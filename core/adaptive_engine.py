import time
import json
import asyncio
import logging
from typing import Any, Optional, AsyncGenerator
from core.config_manager import ConfigManager
from core.router import ModelRouter
from ingestion.vector_indexer import VectorIndexer
from retrieval.bm25_engine import BM25Engine
from retrieval.hybrid_fusion import fuse_rrf, apply_mmr
from retrieval.reranker import rerank
from retrieval.hyde import generate_hypothetical_document
from retrieval.query_expander import expand_query
from analytics.telemetry_logger import TelemetryLogger, track
from analytics.metrics_evaluator import evaluate_metrics

logger = logging.getLogger(__name__)


class AdaptiveEngine:
    """
    Adaptive RAG Orchestrator.
    Manages multi-query expansion, hybrid RRF fusion, neural reranking, MMR diversity,
    small-to-big parent resolution, self-RAG corrective evaluation, and real-time streaming.
    """

    def __init__(self, vector_indexer: VectorIndexer, bm25_engine: BM25Engine):
        self.config_mgr = ConfigManager()
        self.vector_indexer = vector_indexer
        self.bm25_engine = bm25_engine
        self.model_router = ModelRouter(self.config_mgr)

    def get_corpus_tier(self) -> tuple[str, int]:
        total_chunks = self.vector_indexer.count()
        if total_chunks < 50:
            return "Nano", total_chunks
        elif total_chunks <= 5000:
            return "Standard", total_chunks
        else:
            return "Enterprise", total_chunks

    async def _embed_query(self, q):
        vectors = await self.model_router.generate_embeddings([q])
        if not vectors or not vectors[0]:
            raise RuntimeError("No embedding returned")
        return vectors[0]

    @track(name="prepare_rag_context")
    async def _prepare_rag_context(self, query: str, chat_history: Optional[list[dict[str, Any]]] = None, telemetry=None) -> tuple[list[dict[str, Any]], str, TelemetryLogger, str, int]:
        telemetry = telemetry or TelemetryLogger()
        cfg = self.config_mgr.get_config()
        telemetry.settings = {key: getattr(cfg, key) for key in (
            "hybrid_alpha", "mmr_lambda", "top_k_candidates", "top_n_final", "embedding_provider",
            "embedding_model", "provider", "llm_model", "enable_reranker", "enable_hyde", "strict_evidence")}
        with telemetry.stage("Index lookup") as span:
            tier, total_chunks = self.get_corpus_tier()
            span.update(chunks=total_chunks, details=f"{total_chunks} indexed records")
        telemetry.log_span("Retrieval settings", 0, f"alpha={cfg.hybrid_alpha}, top_n={cfg.top_n_final}")
        if not total_chunks:
            telemetry.log_span("Empty index", 0, "Upload documents first", status="skipped")
            return [], "", telemetry, tier, total_chunks

        query_variants = [query]
        all_dense, all_sparse = [], []
        if cfg.hybrid_alpha > 0:
            with telemetry.stage("HyDE" if cfg.enable_hyde else "Query expansion") as span:
                try:
                    extra = ([await generate_hypothetical_document(query, self.model_router, strict=True)]
                             if cfg.enable_hyde else await expand_query(query, self.model_router, strict=True))
                    query_variants = list(dict.fromkeys([query, *(x for x in extra if x)]))
                    span.update(details=f"{len(query_variants)} variants", variants=len(query_variants))
                except Exception as exc:
                    span.update(status="fallback", details=f"{type(exc).__name__}, original query only")
            with telemetry.stage("Query embeddings") as span:
                embeddings = await asyncio.gather(*(self._embed_query(q) for q in query_variants),
                                                  return_exceptions=True)
                errors = [type(x).__name__ for x in embeddings if isinstance(x, Exception)]
                span.update(requested=len(embeddings), failed=len(errors),
                            details=f"{len(errors)} failed out of {len(embeddings)} " + ", ".join(errors))
                if errors:
                    span.update(status="fallback")
            with telemetry.stage("Vector search") as span:
                failed = []
                for vector in embeddings:
                    if isinstance(vector, BaseException):
                        if not isinstance(vector, Exception):
                            raise vector
                        continue
                    try:
                        hits = self.vector_indexer.search_vector(query_text="", top_k=cfg.top_k_candidates,
                                                                query_embedding=vector)
                    except Exception as exc:
                        failed.append(type(exc).__name__)
                        continue
                    all_dense.extend(dict(hit, variant_rank=i) for i, hit in enumerate(hits, 1))
                span.update(hits=len(all_dense), failed=len(failed),
                            details=f"{len(all_dense)} vector hits " + ", ".join(failed))
                if failed or not all_dense:
                    span.update(status="fallback")
                if cfg.hybrid_alpha == 1 and not all_dense:
                    raise RuntimeError("Dense retrieval unavailable. Check embedding model and index dimensions.")
            if not all_dense:
                telemetry.log_span("BM25 fallback", 0, "No vector hits. Check embeddings and dimensions.",
                                   status="fallback")
        if cfg.hybrid_alpha < 1:
            with telemetry.stage("BM25 search") as span:
                for q in ([query] if cfg.enable_hyde else query_variants):
                    hits = self.bm25_engine.search(query=q, top_k=cfg.top_k_candidates)
                    all_sparse.extend(dict(hit, variant_rank=i) for i, hit in enumerate(hits, 1))
                span.update(hits=len(all_sparse), details=f"{len(all_sparse)} keyword hits")

        with telemetry.stage("RRF Hybrid Fusion") as span:
            fused_candidates = fuse_rrf(all_dense, all_sparse, alpha=cfg.hybrid_alpha, k=60)
            span.update(candidates=len(fused_candidates), details=f"{len(fused_candidates)} unique candidates")
        if cfg.enable_reranker and fused_candidates:
            with telemetry.stage("Cross-encoder reranking") as span:
                fused_candidates = await asyncio.to_thread(rerank, query, fused_candidates[:cfg.top_k_candidates],
                                                           top_n=cfg.top_k_candidates)
                if "rerank_score" not in fused_candidates[0]:
                    span.update(status="fallback", details="Reranker unavailable, retained fusion order")

        started = time.perf_counter()
        unique = {}
        for hit in fused_candidates[:cfg.top_k_candidates]:
            pid = hit["metadata"].get("parent_id") or hit["chunk_id"]
            unique.setdefault(pid, hit)
        final_contexts = apply_mmr(list(unique.values()), top_n=cfg.top_n_final, mmr_lambda=cfg.mmr_lambda)
        telemetry.log_span("MMR selection", (time.perf_counter()-started)*1000,
                           f"{len(final_contexts)} of {len(unique)} distinct parents", selected=len(final_contexts))
        started = time.perf_counter()
        parent_ids = [c["metadata"].get("parent_id") for c in final_contexts]
        parent_map = self.vector_indexer.get_by_ids([pid for pid in parent_ids if pid]) if final_contexts else {}
        context_blocks = []
        for i, c in enumerate(final_contexts, start=1):
            pid = c.get("metadata", {}).get("parent_id")
            resolved_content = parent_map.get(pid, c["content"]) if pid else c["content"]
            if resolved_content != c["content"]:
                c["matched_excerpt"] = c["content"]
                c["content"] = resolved_content
            src = c.get("metadata", {}).get("source", "Unknown")
            pg = c.get("metadata", {}).get("page", 1)
            context_blocks.append(f"[Document {i} | Source: {src} (Page {pg})]\n{resolved_content}")

        formatted_context = "\n\n---\n\n".join(context_blocks)
        missing = sum(1 for pid in parent_ids if pid and pid not in parent_map)
        telemetry.log_span("Context assembly", (time.perf_counter()-started)*1000,
                           f"{len(formatted_context)} characters, {missing} missing parents",
                           status="fallback" if missing else "ok", missing=missing)
        return final_contexts, formatted_context, telemetry, tier, total_chunks

    async def execute_rag_pipeline(self, query, chat_history=None, telemetry=None):
        async for event in self.answer_events(query, chat_history, stream=False, telemetry=telemetry):
            if event["type"] == "result":
                return event["result"]
        raise RuntimeError("Incomplete answer.")

    async def answer_events(self, query, chat_history=None, stream=True, telemetry=None):
        cfg = self.config_mgr.get_config()
        final_contexts, formatted_context, telemetry, tier, total_chunks = await self._prepare_rag_context(query, chat_history, telemetry)

        system_instruction = (
            "You are an expert AI Assistant answering user questions strictly using the provided Context Documents.\n"
            "Rules:\n"
            "1. Base your answer ONLY on the information contained in the Context Documents.\n"
            "2. If the answer cannot be determined from the Context Documents, state clearly: 'I cannot find relevant information in the uploaded documents to answer this question.'\n"
            "3. Be concise, direct, and structured."
        )

        history_prompt = ""
        if chat_history and len(chat_history) > 0:
            history_lines = []
            for m in chat_history[-6:]:
                role = "User" if m.get("role") == "user" else "Assistant"
                content = m.get("content", "")
                history_lines.append(f"{role}: {content}")
            history_prompt = "Recent Conversation History:\n" + "\n".join(history_lines) + "\n\n"

        prompt = f"{history_prompt}Context Documents:\n{formatted_context}\n\nUser Question: {query}\n\nAnswer:"

        yield {"type": "header", "contexts": final_contexts, "model": cfg.llm_model,
               "provider": cfg.provider, "telemetry": telemetry.get_waterfall()}
        with telemetry.stage("LLM synthesis") as span:
            if not final_contexts:
                span.update(status="skipped", details="No retrieved passages")
                answer_text = "I cannot find relevant information in the uploaded documents to answer this question."
            elif stream and not cfg.strict_evidence:
                parts = []
                async for token in self.model_router.stream_completion(prompt=prompt, system_prompt=system_instruction):
                    parts.append(token)
                    yield {"type": "token", "content": token}
                answer_text = "".join(parts)
            else:
                response = await self.model_router.generate_completion(prompt=prompt, system_prompt=system_instruction)
                answer_text = response["content"]
            if not answer_text.strip():
                raise RuntimeError("The provider returned no answer.")
        metrics = evaluate_metrics(query, answer_text, final_contexts)

        if final_contexts and cfg.strict_evidence and metrics["faithfulness"] < 0.70 and answer_text:
            logger.warning(f"Self-RAG Corrective Triggered! Faithfulness score low ({metrics['faithfulness']}). Re-synthesizing with strict grounding...")
            strict_system = (
                "STRICT GROUNDING MODE: You are an ultra-precise Q&A model.\n"
                "Your previous answer had low faithfulness to the source text.\n"
                "Answer the user's question USING ONLY EXACT FACTS explicitly stated in the Context Documents below.\n"
                "Do NOT extrapolate or assume anything. Quote or closely rephrase source sentences."
            )
            with telemetry.stage("Evidence review"):
                refined_resp = await self.model_router.generate_completion(
                    prompt=prompt,
                    system_prompt=strict_system,
                    temperature=0.0
                )
            if refined_resp.get("content"):
                answer_text = refined_resp["content"]
                metrics = evaluate_metrics(query, answer_text, final_contexts)

        if stream and (cfg.strict_evidence or not final_contexts):
            yield {"type": "token", "content": answer_text}
        waterfall = telemetry.get_waterfall()
        yield {"type": "result", "result": {
            "query": query,
            "answer": answer_text,
            "contexts": final_contexts,
            "metrics": metrics,
            "telemetry": waterfall,
            "model": cfg.llm_model,
            "provider": cfg.provider,
            "corpus_tier": tier,
            "total_chunks_searched": total_chunks
        }}

    async def execute_rag_stream(self, query, chat_history=None, on_result=None):
        telemetry = TelemetryLogger()
        try:
            async for event in self.answer_events(query, chat_history, telemetry=telemetry):
                if event["type"] == "result" and on_result:
                    on_result(event["result"])
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            message = str(exc) if isinstance(exc, RuntimeError) else "Query failed. Check the model service."
            yield "data: " + json.dumps({"type": "error", "message": message, "telemetry": telemetry.failure(exc)}) + "\n\n"
        yield "data: [DONE]\n\n"
