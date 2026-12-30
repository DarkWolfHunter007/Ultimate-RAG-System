# External evaluation on dev

Run each experiment separately from the repository root. Use a fresh test environment and keep downloads out of the runtime. The helper downloads public datasets and model files under `data/benchmarks`. No user documents, chat data or production index are needed.

```bash
python -m venv .bench
source .bench/bin/activate
python -m pip install -r tests/benchmarks/requirements.txt
```

Tests used Python 3.12 on CPU. The quantized ONNX files target x86 AVX2. The standard runtime archive excludes this directory.

## Development targets after v1.5.0

Use these as project goals. Each row compares a specific configuration with a baseline. These experiments leave runtime model defaults unchanged.

| Measure | Baseline | Candidate | Goal | Outcome |
| --- | ---: | ---: | ---: | --- |
| SciFact Recall@10 | 84.27% | 84.22% | 85% | Miss |
| SciFact nDCG@10 | 0.69136 | 0.70921 | 0.70 | Pass |
| Complete answers on 16 development questions | 7/16 | 12/16 | 75% | Pass |
| TREC nDCG@20 | 0.32347 | 0.32732 | Beat supplied order | Small gain |
| TREC nDCG@100 | 0.24574 | 0.24964 | Beat supplied order | Small gain |
| TREC Recall@100 | 13.08% | 13.23% | Beat supplied order | Small gain |

A uniform 90% threshold is impossible. Under the [published judgments and fixed cutoffs](results/ceilings.json), even a perfect ranking reaches at most 11.30% mean SciFact Precision@10 and 50.43% mean TREC Recall@100. Some queries have fewer than ten relevant documents, while others have more than 100. The TREC ceiling ignores candidate pool restrictions.

* [SciFact](results/bge.json) compares equal-weight BM25 hybrids without MMR. Replacing MiniLM with quantized BGE-small-en-v1.5 improved ranking and MAP@10 (0.63717 to 0.66129). Precision@10 stayed at 9.40%. The harness uses normalized CLS vectors, a query instruction and 256 tokens. The report also records dense-only and alternative fusion settings.
* [TREC](trec_candidate.json) applies a bounded boost for term coverage, early matches and consecutive query terms to the supplied order on 301 topics. This measures reranking within an existing pool. Small gains may be noise.
* [QA](qa_results.json) uses BGE hybrid retrieval at weight 0.65 with one page and FLAN-T5-small. Correct page retrieval rose from 13 to 16. Manual labels scored with RAGChecker gave 81.25% answer precision and faithfulness and 75% recall and F1. A separate experiment quoted the whole short source when the answer was absent verbatim. It changed three responses and reached 15/16 complete. We designed that rule after inspecting these answers, so it needs fresh questions before adoption. Changed predictions require new [claim labels](qa_reviewed.json).

Run the following in the test environment. Keep the existing benchmark data and scores separate from production indexes.

```bash
bash tests/benchmarks/prepare.sh beir
bash tests/benchmarks/prepare.sh bge
python tests/benchmarks/bge_run.py data/benchmarks/beir
bash tests/benchmarks/prepare.sh trec
python tests/benchmarks/trec_candidate.py data/benchmarks/trec
python tests/benchmarks/ceilings.py data/benchmarks/beir/scifact/qrels/test.tsv data/benchmarks/trec/qrels.txt
bash tests/benchmarks/prepare.sh claims
python tests/benchmarks/qa_semantic.py data/benchmarks/beir data/benchmarks/flan data/benchmarks/ragchecker-src
```

## 1. BEIR SciFact retrieval

```bash
bash tests/benchmarks/prepare.sh beir
python tests/benchmarks/beir_run.py data/benchmarks/beir
```

The [BEIR](https://github.com/beir-cellar/beir) SciFact test split has 300 queries and 5,183 documents. Each document is its title plus abstract. The experiment uses the app's BM25, weighted reciprocal rank fusion and maximal marginal relevance (MMR). It compares an exact cosine index built with all-MiniLM-L6-v2 (256 tokens) against keyword search. Hybrid uses 20 hits per channel at equal weights. TinyBERT ms-marco-TinyBERT-L-2-v2 rescores the top 20 fused candidates with a 512-token pair limit. Both models use quantized ONNX inference. Query rewriting, chunking, Chroma approximate search and the answer model are outside this test.

The report includes both the initial top ten and the ten selected with MMR at 0.5. The score files use pytrec_eval over the official test judgments. Higher nDCG means more relevant evidence appeared earlier. Recall@10 measures the fraction of judged relevant documents retrieved. `--reuse` replays the saved cosine matrix and reranker scores. Only use it when the dataset, model, tokenization and candidates have stayed fixed. Rebuild from scratch for a changed experiment.

### Measured results

| Method | nDCG@10 | Recall@10 | nDCG@10 with MMR | Recall@10 with MMR |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.66734 | 0.79367 | 0.64731 | 0.78367 |
| MiniLM | 0.64485 | 0.78833 | 0.63422 | 0.79100 |
| Hybrid | **0.69136** | **0.84267** | 0.67239 | 0.80489 |
| Hybrid with TinyBERT | 0.68420 | 0.81917 | 0.68382 | 0.82250 |

The [initial run](results/beir-before.json) revealed that MMR used the old fusion score after the first reranked result. The [corrected replay](results/beir.json) uses normalized cross-encoder scores when present. For reranked hybrid with MMR, recall rose from 0.81222 to 0.82250, while nDCG fell from 0.69113 to 0.68382. The other seven rankings were unchanged. These are observations on the same test set used to diagnose the issue. Confirm on a separate held-out corpus before changing defaults.

To approximate the strongest tested ordering, use alpha 0.5, MMR lambda 1, reranking off, 20 candidates and 10 final passages. Live results may differ with provider embeddings, query expansion and chunking. The application defaults have not been changed.

## 2. TREC RAG 2024 candidate ranking

```bash
bash tests/benchmarks/prepare.sh trec
python tests/benchmarks/trec_run.py data/benchmarks/trec
```

The 1.22 GB [LDI-lab candidate file](https://huggingface.co/datasets/LDI-lab/trec-rag-2024) supplies 1,000 candidates per question. For each pool, the script rebuilds BM25 from the candidate texts. It compares the new ranking and the supplied order against [TREC's UMBRELA judgments](https://trec-rag.github.io/annoucements/umbrela-qrels/). These are machine judgments. Pool-local document frequencies differ from full-corpus frequencies. This is a candidate ranking experiment, with no end-to-end TREC submission or generation score.

## 3. RAGChecker single-fact diagnostic

```bash
bash tests/benchmarks/prepare.sh claims
python tests/benchmarks/claims_run.py data/benchmarks/flan
python tests/benchmarks/claims_run.py data/benchmarks/flan data/benchmarks/ragchecker-src
```

The first command after setup runs the app's answer pipeline over the 16 synthetic questions and 12 known pages. It uses BM25, up to three contexts, no evidence retry and a CPU FLAN-T5-small test adapter. FLAN consumes the user prompt only. The second command validates the output against reviewed annotations before calling the upstream [RAGChecker](https://github.com/amazon-science/RAGChecker) metric functions. The scorer refuses to reuse annotations if answers or rankings change. Correctness and completeness are separate from support in retrieved text. An abstention has no factual claims. Interpret the all-query average with care because the upstream functions give empty claims zero credit. This is a small labeled diagnostic. It does not run RefChecker's automated extraction and entailment models or represent a configured production LLM.

## 4. OmniDocBench text recognition

```bash
bash tests/benchmarks/prepare.sh omni
python tests/benchmarks/omni_run.py data/benchmarks/omni
```

The default command calls the configured OXR service and stops if unavailable. Use the [runtime setup](../../README.md#ocr-for-scanned-pages-and-images) first. A separate CPU control uses `--engine tesseract` with the Tesseract binary and English language data. There is no automatic engine substitution.

[OmniDocBench](https://github.com/opendatalab/OmniDocBench) is sampled in annotation order. Use the first two eligible English pages per source category and the first non-ignored text block of at least 80 characters without a dollar sign. Use gold coordinates with three pixels of padding. Normalize Unicode NFKC and whitespace, retain case and punctuation, then divide total edit distance by total reference characters. Lower character error rate is better. The sample excludes layout detection, reading order, tables, math scoring and other languages. It is not an official full-page OmniDocBench score.

## Results and limits for the other stages

### TREC RAG retrieval

The [301-topic run](results/trec.json) used 108,479 graded judgments.

| Ordering | nDCG@20 | nDCG@100 | Recall@100 |
| --- | ---: | ---: | ---: |
| Supplied BM25 ranking | 0.32347 | 0.24574 | 0.13083 |
| App BM25 recomputed inside each pool | 0.19105 | 0.16280 | 0.08577 |

Recomputing BM25 from a selected candidate pool lost relevant passages. Retain original ranks when importing pre-ranked results. This comparison cannot isolate the effects of tokenization, parameters and corpus statistics.

### RAGChecker

[Reviewed annotations](reviewed-claims.json) and [computed metrics](results/claims.json) cover 16 questions. Seven answers were complete, one identified a cabinet but omitted the ID, four confused similar records, one was a non-answer and three abstained when BM25 found no evidence. Each factual short answer was interpreted in the context of its question. For example, a count from the west tunnel does not support the same count for the east tunnel.

| Mean over 16 cases | Score |
| --- | ---: |
| Claim recall in retrieved evidence | 0.8125 |
| Context precision | 0.46875 |
| Answer precision | 0.5000 |
| Answer recall | 0.4375 |
| Answer F1 | 0.4375 |
| Faithfulness | 0.5000 |

These are metrics from the upstream computation module with manually assigned claim labels. They differ from the app's vocabulary overlap indicators. The FLAN adapter removes source wrappers and formats the passages as a reading question because the unadapted prompt produced empty answers. The adapter and small synthetic set limit generalization.

### OmniDocBench English region sample

The two engines received the same 14 English text crops from seven source categories. They contained 4,052 normalized reference characters.

| Engine | Character edits | Character error rate |
| --- | ---: | ---: |
| [Hosted SoMark OXR](results/omni-oxr.json) | 15 | 0.3702% |
| [Tesseract 5.5.0 control](results/omni-tesseract.json) | 29 | 0.7157% |

One newspaper crop accounted for 11 of the 15 OXR edits. The hosted service used the public OXR API documented on the [OXR-1.0 model card](https://huggingface.co/SoMarkAI/OXR-1.0). The server's exact model revision was not independently verified. No private documents were sent. This test used an opt-in proxy setting required by the test environment. The runtime still defaults to loopback with environment proxies disabled.

## Reading the results

The experiments measure different stages. Do not combine their metrics into an overall accuracy score. Before release, repeat the retrieval and answer checks on a held-out set from your real documents with the intended embedding and answer models. Include unanswerable questions, similar document versions, scanned pages and multi-source questions.
