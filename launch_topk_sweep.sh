#!/usr/bin/env bash
# Zero-shot RAG top-k sweep for MedGemma-1.5 and Gemma-4 on ENT.
# k=3 already logged (§18.6.1 / §19.0). Sweeping k ∈ {1, 5, 10}.
# Gemma-4 runs first (fast, ~6 min/k); MedGemma-1.5 second (~25 min/k).
cd /home/trnhquchuy/testis/medical-benchmark
source ~/miniconda3/etc/profile.d/conda.sh && conda activate ent_bench

run_one() {
  local model_path=$1 model_type=$2 tag=$3 k=$4
  local out="/home/trnhquchuy/testis/medical-benchmark/output/ent_${tag}_rag_infer_k${k}"
  echo ""
  echo "==================================================================="
  echo "[topk-sweep] $(date -u)  $tag  k=$k"
  echo "==================================================================="
  python run_bench.py \
    --dataset ent --method rag \
    --model_path "$model_path" --model_type "$model_type" \
    --index_path /home/trnhquchuy/testis/faiss_index --top_k "$k" \
    --dataset_dir /home/trnhquchuy/testis/dataset \
    --image_dir /home/trnhquchuy/testis/dataset/ent_images \
    --split_dir /home/trnhquchuy/testis/splitted_data_id/ENT \
    --output_dir "$out" \
    --output_csv "$out/evaluation.csv" \
    --batch_size 4
  echo "[topk-sweep] $tag k=$k EXIT_CODE=$?"
}

# ---- Gemma 4 first (fast) ----
for k in 1 5 10; do
  run_one "google/gemma-4-E4B-it" "gemma4" "gemma4" "$k"
done

# ---- MedGemma 1.5 second (slow) ----
for k in 1 5 10; do
  run_one "google/medgemma-1.5-4b-it" "medgemma15" "medgemma15" "$k"
done

echo "[topk-sweep] ALL DONE at $(date -u)"
