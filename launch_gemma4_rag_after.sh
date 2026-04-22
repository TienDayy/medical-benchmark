#!/usr/bin/env bash
# Waits for the Direct+LoRA training (PID $WAIT_PID) to exit, then launches
# the Gemma 4 RAG+LoRA training. Queued from the main session so the two
# jobs run back-to-back on the single GPU without OOM risk.
WAIT_PID=${WAIT_PID:-94238}
echo "[queue] waiting on PID $WAIT_PID ..."
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
echo "[queue] $WAIT_PID exited at $(date -u)  — launching Gemma 4 RAG+LoRA"

source ~/miniconda3/etc/profile.d/conda.sh && conda activate ent_bench
cd /home/trnhquchuy/testis/medical-benchmark
exec python run_train.py \
  --model_path google/gemma-4-E4B-it \
  --model_type gemma4 \
  --dataset ent \
  --dataset_dir /home/trnhquchuy/testis/dataset \
  --image_dir /home/trnhquchuy/testis/dataset/ent_images \
  --split_dir /home/trnhquchuy/testis/splitted_data_id/ENT \
  --output_dir /home/trnhquchuy/testis/medical-benchmark/output/lora_gemma4_rag \
  --use_rag --index_path /home/trnhquchuy/testis/faiss_index --top_k 3 \
  --lora_r 16 --lora_alpha 16 --lora_dropout 0.05 \
  --num_epochs 3 --batch_size 4 --gradient_accumulation_steps 4 \
  --learning_rate 2e-4 --val_ratio 0.1 --seed 42 \
  --report_to none
