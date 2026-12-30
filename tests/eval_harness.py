"""Evaluate the actual context selection against reviewed source, page and evidence labels."""
import argparse
import asyncio
import json
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def norm(text):
    return " ".join(text.casefold().split())


def evaluate(cases, results, k):
    if not cases or len(cases) != len(results) or k < 1:
        raise ValueError("Provide one ranked list per question and a positive K.")
    rows = []
    for case, result in zip(cases, results):
        if not case.get("source") or not case.get("page") or not norm(case.get("evidence", "")):
            raise ValueError("Each question needs source, page and a reviewed evidence quote.")
        ranked, rank = [], None
        for i, hit in enumerate(result["contexts"][:k], 1):
            meta = hit["metadata"]
            match = (meta["source"] == case["source"] and meta["page"] == case["page"]
                     and norm(case["evidence"]) in norm(hit["content"]))
            if match and rank is None:
                rank = i
            ranked.append({"source": meta["source"], "page": meta["page"], "match": match,
                           "excerpt": hit["content"][:180]})
        rows.append({**case, "rank": rank, "retrieved": ranked,
                     "steps": result["telemetry"]["spans"]})
    ranks = [r["rank"] for r in rows if r["rank"]]
    n = len(rows)
    return {"queries": n, "k": k, "hit_at_1": ranks.count(1)/n, "hit_at_k": len(ranks)/n,
            "mrr_at_k": sum(1/r for r in ranks)/n,
            "ndcg_at_k": sum(1/math.log2(1+r) for r in ranks)/n, "cases": rows}


async def demo():
    import fitz
    from unittest.mock import patch
    from core.adaptive_engine import AdaptiveEngine
    from ingestion.multi_parser import parse_file
    from ingestion.semantic_chunker import SemanticChunker
    from retrieval.bm25_engine import BM25Engine

    fixture = json.loads(Path(__file__).with_name("sample.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sample.pdf"
        with fitz.open() as doc:
            for paragraph in fixture["pages"]:
                doc.new_page().insert_textbox((40, 40, 530, 700), paragraph)
            doc.save(path)
        chunks = SemanticChunker().chunk_documents(parse_file(str(path), path.name))
        bm = BM25Engine()
        bm.index_chunks(chunks)

        class Index:
            def count(self):
                return len(chunks)

            def get_by_ids(self, ids):
                return {c["chunk_id"]: c["content"] for c in chunks if c["chunk_id"] in ids}

        with patch("core.config_manager.CONFIG_FILE_PATH", str(Path(tmp)/"config.json")):
            engine = AdaptiveEngine(Index(), bm)
            engine.config_mgr.update_config({"hybrid_alpha": 0, "top_n_final": 5})
            results = []
            for case in fixture["cases"]:
                contexts, _, telemetry, _, _ = await engine._prepare_rag_context(case["query"])
                results.append({"contexts": contexts, "telemetry": telemetry.get_waterfall()})
            return fixture["cases"], results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, help="Reviewed labels for the running test server")
    parser.add_argument("--report", type=Path)
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()
    if args.cases:
        import httpx
        cases = json.loads(args.cases.read_text(encoding="utf-8"))
        results = []
        with httpx.Client(base_url="http://127.0.0.1:8000", timeout=180, trust_env=False) as client:
            cfg = client.get("/api/config").raise_for_status().json()
            if args.k > cfg["top_n_final"]:
                parser.error("K exceeds the configured final context limit.")
            for case in cases:
                response = client.post("/api/retrieve", json={"query": case["query"]})
                results.append(response.raise_for_status().json())
        settings = {key: cfg[key] for key in ("provider", "llm_model", "embedding_provider",
                    "embedding_model", "hybrid_alpha", "mmr_lambda", "top_n_final",
                    "top_k_candidates", "enable_reranker", "enable_hyde")}
    else:
        if args.k > 5:
            parser.error("Sample supports K up to 5.")
        cases, results = asyncio.run(demo())
        settings = {"mode": "sample PDF, BM25 only"}
    report = evaluate(cases, results, args.k)
    report["settings"] = settings
    for row in report["cases"]:
        print(row["rank"] or "MISS", row["query"], "=>", row["source"], row["page"])
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
