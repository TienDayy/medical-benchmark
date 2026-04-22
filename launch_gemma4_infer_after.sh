#!/usr/bin/env bash
# Queued chain: waits for Gemma 4 RAG+LoRA training (PID 98978) to exit,
# then runs two inferences serially on the freed GPU:
#   1. Direct+LoRA  (adapter: output/lora_gemma4)
#   2. RAG+LoRA     (adapter: output/lora_gemma4_rag, --method rag)
# Both detached via run_bench.py (the main.py-substring-dodge wrapper).
WAIT_PID=${WAIT_PID:-98978}
cd /home/trnhquchuy/testis/medical-benchmark

echo "[queue-infer] waiting on PID $WAIT_PID (Gemma 4 RAG+LoRA training) ..."
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
echo "[queue-infer] $WAIT_PID exited at $(date -u) — starting Direct+LoRA inference"

source ~/miniconda3/etc/profile.d/conda.sh && conda activate ent_bench

# ----- Inference 1: Direct+LoRA -----
python run_bench.py \
  --dataset ent --method lora \
  --model_path google/gemma-4-E4B-it --model_type gemma4 \
  --adapter_path /home/trnhquchuy/testis/medical-benchmark/output/lora_gemma4 \
  --dataset_dir /home/trnhquchuy/testis/dataset \
  --image_dir /home/trnhquchuy/testis/dataset/ent_images \
  --split_dir /home/trnhquchuy/testis/splitted_data_id/ENT \
  --output_dir /home/trnhquchuy/testis/medical-benchmark/output/ent_gemma4_direct_lora \
  --output_csv /home/trnhquchuy/testis/medical-benchmark/output/ent_gemma4_direct_lora/evaluation.csv \
  --batch_size 4
echo "[queue-infer] Direct+LoRA inference EXIT_CODE=$?  at $(date -u)"

# ----- Inference 2: RAG+LoRA -----
python run_bench.py \
  --dataset ent --method rag \
  --model_path google/gemma-4-E4B-it --model_type gemma4 \
  --adapter_path /home/trnhquchuy/testis/medical-benchmark/output/lora_gemma4_rag \
  --index_path /home/trnhquchuy/testis/faiss_index --top_k 3 \
  --dataset_dir /home/trnhquchuy/testis/dataset \
  --image_dir /home/trnhquchuy/testis/dataset/ent_images \
  --split_dir /home/trnhquchuy/testis/splitted_data_id/ENT \
  --output_dir /home/trnhquchuy/testis/medical-benchmark/output/ent_gemma4_rag_lora \
  --output_csv /home/trnhquchuy/testis/medical-benchmark/output/ent_gemma4_rag_lora/evaluation.csv \
  --batch_size 4
echo "[queue-infer] RAG+LoRA inference EXIT_CODE=$?  at $(date -u)"
echo "[queue-infer] ALL DONE"
