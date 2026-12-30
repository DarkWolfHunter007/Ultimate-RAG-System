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

    async def _embed_query(self, q: str) -> Optional[list[float]]:
        try:
            emb_res = await self.model_router.generate_embeddings([q])
            return emb_res[0] if (emb_res and len(emb_res) > 0) else None
        except Exception as e:
            logger.warning("Query embedding unavailable (%s)", type(e).__name__)
            return None

    @track(name="prepare_rag_context")
    async def _prepare_rag_context(self, query: str, chat_history: Optional[list[dict[str, Any]]] = None) -> tuple[list[dict[str, Any]], str, TelemetryLogger, str, int]:
        telemetry = TelemetryLogger()
        cfg = self.config_mgr.get_config()
        tier, total_chunks = self.get_corpus_tier()

        telemetry.log_span("Retrieval settings", 0, f"alpha={cfg.hybrid_alpha}, top_n={cfg.top_n_final}")
        if not total_chunks:
            return [], "", telemetry, tier, total_chunks
        t0 = time.perf_counter()
        query_variants = [query]
        if cfg.hybrid_alpha > 0:
            if cfg.enable_hyde:
                hypo = await generate_hypothetical_document(query, self.model_router)
                if hypo and hypo != query:
                    query_variants.append(hypo)
            else:
                expanded = await expand_query(query, self.model_router)
                query_variants = list(dict.fromkeys([query, *expanded]))
            telemetry.log_span("HyDE" if cfg.enable_hyde else "Query expansion",
                               (time.perf_counter() - t0) * 1000, f"{len(query_variants)} variants")

        t_search = time.perf_counter()
        embeddings = ([None] * len(query_variants) if cfg.hybrid_alpha == 0 else
                      await asyncio.gather(*(self._embed_query(q) for q in query_variants)))
        all_dense, all_sparse = [], []
        for q, vector in zip(query_variants, embeddings):
            if vector:
                dense = self.vector_indexer.search_vector(query_text=q, top_k=cfg.top_k_candidates,
                                                         query_embedding=vector)
                all_dense.extend(dict(hit, variant_rank=i) for i, hit in enumerate(dense, 1))
            if cfg.hybrid_alpha < 1 and not (cfg.enable_hyde and q != query):
                sparse = self.bm25_engine.search(query=q, top_k=cfg.top_k_candidates)
                all_sparse.extend(dict(hit, variant_rank=i) for i, hit in enumerate(sparse, 1))
        if cfg.hybrid_alpha and not all_dense:
            if cfg.hybrid_alpha == 1:
                raise RuntimeError("Dense retrieval unavailable. Check embedding model and index dimensions.")
            telemetry.log_span("BM25 fallback", 0, "No vector hits. Check embedding configuration.")
        elif cfg.hybrid_alpha and not all(embeddings):
            telemetry.log_span("Partial embedding failure", 0)

        telemetry.log_span("Hybrid Vector + BM25 Search", (time.perf_counter() - t_search) * 1000, f"Aggregated {len(all_dense)} vector & {len(all_sparse)} BM25 hits across variants")

        t_fusion = time.perf_counter()
        fused_candidates = fuse_rrf(all_dense, all_sparse, alpha=cfg.hybrid_alpha, k=60)
        telemetry.log_span("RRF Hybrid Fusion", (time.perf_counter() - t_fusion) * 1000, f"Fused into {len(fused_candidates)} candidates (alpha={cfg.hybrid_alpha})")

        t_rerank = time.perf_counter()
        if cfg.enable_reranker and fused_candidates:
            fused_candidates = await asyncio.to_thread(rerank, query, fused_candidates[:cfg.top_k_candidates], top_n=cfg.top_k_candidates)
            telemetry.log_span("Cross-Encoder Neural Rerank" if "rerank_score" in fused_candidates[0] else "Reranker unavailable", (time.perf_counter() - t_rerank) * 1000)

        unique = {}
        for hit in fused_candidates[:cfg.top_k_candidates]:
            pid = hit["metadata"].get("parent_id") or hit["chunk_id"]
            unique.setdefault(pid, hit)
        final_contexts = apply_mmr(list(unique.values()), top_n=cfg.top_n_final, mmr_lambda=cfg.mmr_lambda)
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
        return final_contexts, formatted_context, telemetry, tier, total_chunks

    async def execute_rag_pipeline(self, query, chat_history=None):
        async for event in self.answer_events(query, chat_history, stream=False):
            if event["type"] == "result":
                return event["result"]
        raise RuntimeError("Incomplete answer.")

    async def answer_events(self, query, chat_history=None, stream=True):
        cfg = self.config_mgr.get_config()
        final_contexts, formatted_context, telemetry, tier, total_chunks = await self._prepare_rag_context(query, chat_history)

        t_llm = time.perf_counter()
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
        if not final_contexts:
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
        if final_contexts:
            telemetry.log_span("LLM synthesis", (time.perf_counter() - t_llm) * 1000, cfg.llm_model)
        metrics = evaluate_metrics(query, answer_text, final_contexts)

        if final_contexts and cfg.strict_evidence and metrics["faithfulness"] < 0.70 and answer_text:
            logger.warning(f"Self-RAG Corrective Triggered! Faithfulness score low ({metrics['faithfulness']}). Re-synthesizing with strict grounding...")
            t_refine = time.perf_counter()
            strict_system = (
                "STRICT GROUNDING MODE: You are an ultra-precise Q&A model.\n"
                "Your previous answer had low faithfulness to the source text.\n"
                "Answer the user's question USING ONLY EXACT FACTS explicitly stated in the Context Documents below.\n"
                "Do NOT extrapolate or assume anything. Quote or closely rephrase source sentences."
            )
            refined_resp = await self.model_router.generate_completion(
                prompt=prompt,
                system_prompt=strict_system,
                temperature=0.0
            )
            telemetry.log_span("Self-RAG Refinement Pass", (time.perf_counter() - t_refine) * 1000)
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
        try:
            async for event in self.answer_events(query, chat_history):
                if event["type"] == "result" and on_result:
                    on_result(event["result"])
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            message = str(exc) if isinstance(exc, RuntimeError) else "Query failed. Check the model service."
            yield "data: " + json.dumps({"type": "error", "message": message}) + "\n\n"
        yield "data: [DONE]\n\n"
