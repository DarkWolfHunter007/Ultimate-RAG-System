#!/usr/bin/env bash
# Run from the repository root. Only downloads public test inputs into the chosen directory.
set -euo pipefail
root=${2:-data/benchmarks}
get() {
    mkdir -p "$(dirname "$2")"
    if [ ! -s "$2" ]; then
        curl --fail --location --retry 2 --output "$2.part" "$1"
        mv "$2.part" "$2"
    fi
}
case "${1:-}" in
bge)
    get https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/main/tokenizer.json "$root/beir/tokenizer.json"
    get https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main/onnx/model_quantized.onnx "$root/beir/model.onnx"
    ;;
beir)
    dir="$root/beir"
    get https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip "$dir/scifact.zip"
    python -m zipfile -e "$dir/scifact.zip" "$dir"
    for id in sentence-transformers/all-MiniLM-L6-v2 cross-encoder/ms-marco-TinyBERT-L-2-v2; do
        for file in tokenizer.json onnx/model_quint8_avx2.onnx; do
            get "https://huggingface.co/$id/resolve/main/$file" "$dir/${id%/*}/${file##*/}"
        done
    done
    ;;
trec)
    get https://trec-rag.github.io/assets/txt/qrels.rag24.test-umbrela-all.txt "$root/trec/qrels.txt"
    get https://huggingface.co/datasets/LDI-lab/trec-rag-2024/resolve/9ef7b682f2bfe82bea6b53ce9940b5e30af7d989/bm25.top1000.rag24.test.jsonl "$root/trec/candidates.jsonl"
    ;;
claims)
    for file in tokenizer.json onnx/encoder_model_quantized.onnx onnx/decoder_model_quantized.onnx; do
        get "https://huggingface.co/Xenova/flan-t5-small/resolve/main/$file" "$root/flan/${file##*/}"
    done
    if [ ! -d "$root/ragchecker-src" ]; then
        git clone https://github.com/amazon-science/RAGChecker.git "$root/ragchecker-src"
        git -C "$root/ragchecker-src" checkout --detach 6091f08c00e676e87a970f2aeb4a23a484746348
    fi
    ;;
omni)
    base=https://huggingface.co/datasets/opendatalab/OmniDocBench/resolve/aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec
    get "$base/OmniDocBench.json" "$root/omni/OmniDocBench.json"
    python tests/benchmarks/omni_run.py "$root/omni" --engine list > "$root/omni/pages.txt"
    while read -r name; do
        get "$base/images/$name" "$root/omni/${name##*/}"
    done < "$root/omni/pages.txt"
    ;;
*) echo "Use bash tests/benchmarks/prepare.sh beir|bge|trec|claims|omni [data-directory]" >&2; exit 2 ;;
esac
