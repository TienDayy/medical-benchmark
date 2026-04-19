# Day 1 Report — Infrastructure Complete

Date: 2026-04-18
Phase: A (HP sweep infrastructure)

---

## 1. What was built

### 1.1 `scripts/hp_sweep.py` — unified HP sweep driver

One script that handles **both CT and ENT** datasets.

**Pipeline per HP config:**
1. Train LoRA with the HP (with `load_best_model_at_end=True` already set)
2. Parse best `eval_loss` + best epoch from the training log
3. Run inference on test with the saved (best-epoch) adapter
4. Append a row to a sweep CSV

**Key design choices:**
- Reuses `baselines.finetune_lora.train` and `main.py` via subprocess (no code duplication)
- Forwards all dataset-specific args: CT uses `--ct_image_dir`/`--train_mapping`/`--test_mapping`, ENT uses `--dataset_dir`/`--image_dir`/`--split_dir`
- Supports `--use_rag` with `--index_path`/`--encoder_path`/`--top_k`
- Supports multiple `--seeds` in one invocation
- `--skip_existing` lets you resume a partial sweep

**CSV schema:**
```
dataset, use_rag, config, seed,
lora_r, lora_alpha, lora_dropout, learning_rate, num_epochs,
best_val_loss, best_epoch,
test_bleu, test_rouge1, test_meteor, test_bert_f1,
adapter_dir, infer_dir
```

The CSV is append-only — running two sweeps writing to the same CSV accumulates rows.

### 1.2 `scripts/retrieve_and_echo.py` — retrieval-only ablations

Three modes, all produce per-sample JSON + `metrics_report.json` in the same format as `main.py` so they plug directly into the results table:

| Mode | What it does | Purpose |
|------|-------------|---------|
| `retrieve_top1` | Return top-1 nearest training conclusion via DCFormer_SigLIP + FAISS, no VLM | **Isolates VLM contribution** over retrieval |
| `retrieve_random` | Return a seeded-random training conclusion | Lower bound on retrieval |
| `retrieve_oracle` | Return the training conclusion with highest token-overlap vs ground truth | Upper bound — "if retrieval were perfect" |

### 1.3 (Nothing new) — `scripts/preprocess_abshene.py` already exists
Used earlier to preprocess the 50-case AbsHeNe dataset. Worth re-noting: it cleans the CSV encoding artifacts (`\ufffd`, stray `?` between digits from corrupted `×` chars).

---

## 2. Validation (unit tests)

### 2.1 HP sweep — 2 configs × 1 epoch on AbsHeNe

Command:
```bash
python scripts/hp_sweep.py \
    --dataset ct \
    --model_path /home/trnhquchuy/testis/models/Med3DVLM-Qwen-2.5-7B \
    --model_type med3dvlm \
    --ct_image_dir /home/trnhquchuy/testis/dataset/abshene_ct_dataset \
    --train_mapping /home/trnhquchuy/testis/splitted_data_id/abshene/train_mapping.json \
    --test_mapping /home/trnhquchuy/testis/splitted_data_id/abshene/test_mapping.json \
    --output_root ./output/unit_test_sweep \
    --results_csv ./output/unit_test_sweep/results.csv \
    --configs "r=4,dropout=0.1,lr=1e-5;r=8,dropout=0.2,lr=1e-5" \
    --num_epochs 1 \
    --val_ratio 0.125 \
    --seeds 42
```

**Result:** both configs ran to completion. `output/unit_test_sweep/results.csv`:

| config | best_val_loss | best_epoch | test_bleu | test_rouge1 | test_meteor | test_bert_f1 |
|--------|:-:|:-:|:-:|:-:|:-:|:-:|
| r=4, dr=0.1, lr=1e-5 | 4.43 | 1.0 | 0.0892 | 0.0955 | 0.1047 | 0.8306 |
| r=8, dr=0.2, lr=1e-5 | 4.42 | 1.0 | 0.0855 | 0.0908 | 0.1030 | 0.8283 |

Both runs: ~1 min train + ~2 min inference = end-to-end ≈ 3 min/config at 1 epoch.
Scaling up to 10 epochs × 5 configs × 3 seeds ≈ ~3.5 h for AbsHeNe (or less with caching).

### 2.2 Retrieve-and-echo — all 3 modes on AbsHeNe

| Mode | BLEU-1 | ROUGE-1 | METEOR | BERTScore-F1 |
|------|:-:|:-:|:-:|:-:|
| `retrieve_random` | 0.1923 | 0.2263 | 0.1820 | 0.8687 |
| `retrieve_top1` | **0.2531** | 0.2640 | 0.2348 | 0.8734 |
| `retrieve_oracle` | 0.3976 | 0.5168 | 0.4929 | 0.9208 |

**Immediate observation (already paper-grade):**
- Retrieve-top1 alone scores BLEU 0.25 on AbsHeNe — **higher than every method we've run so far** (Direct=0.103, Direct+LoRA=0.093, RAG=0.109, RAG+LoRA=0.106)
- This strongly suggests the Med3DVLM (with current prompt) is **hurting** relative to pure retrieval on AbsHeNe
- The oracle upper-bound (BLEU 0.40) shows retrieval has even more headroom
- This is going to be the most interesting row in your paper

Why the huge gap between `retrieve_top1` (BLEU 0.25) and `RAG+VLM` (BLEU 0.11)? The VLM is generating verbose descriptions instead of short conclusions — retrieval produces short text, VLM rewrites it into paragraphs.

---

## 3. Files created/modified today

| Path | Purpose |
|------|---------|
| `scripts/hp_sweep.py` | HP sweep driver (CT + ENT) |
| `scripts/retrieve_and_echo.py` | Retrieve-and-echo / random / oracle ablations |
| `paper_plan.md` | Full 20-day paper plan (from earlier today) |
| `research_guide.md` | Methodology hygiene guide (earlier) |
| `day1.md` | **this file** |

Also under `output/`:
- `unit_test_sweep/` — unit-test sweep results (can delete later)
- `abshene_retrieve_{top1,random,oracle}/` — **keep, these are real paper baselines**

---

## 4. What you should do next (Day 2 checklist)

### Priority 1 — run retrieve-and-echo on MasHene_65 (30 min, trivial)

```bash
cd /home/trnhquchuy/testis/medical-benchmark

# top-1 (uses existing FAISS index on MasHene_65)
python scripts/retrieve_and_echo.py \
    --mode retrieve_top1 \
    --ct_image_dir /home/trnhquchuy/testis/dataset/CT_dataset \
    --test_mapping /home/trnhquchuy/testis/splitted_data_id/MasHene_65/test_mapping_translated.json \
    --train_mapping /home/trnhquchuy/testis/splitted_data_id/MasHene_65/train_mapping_translated.json \
    --index_path ./output/ct_faiss_index \
    --encoder_path /home/trnhquchuy/testis/models/DCFormer_SigLIP \
    --output_dir ./output/mashene_retrieve_top1

# random + oracle (no GPU)
python scripts/retrieve_and_echo.py --mode retrieve_random ... --output_dir ./output/mashene_retrieve_random --seed 42
python scripts/retrieve_and_echo.py --mode retrieve_oracle ... --output_dir ./output/mashene_retrieve_oracle
```

Also do the same for **ENT** — but that requires porting `retrieve_and_echo.py` to ENT (2D PIL images, MedSigLIP encoder). About 1 hour of work; not built yet. You'll need either:
- (a) extend `retrieve_and_echo.py` to accept `--dataset ent`, OR
- (b) a simpler approach: load the existing ENT FAISS index + metadata manually and emit top-1 echoes.

### Priority 2 — real HP sweep on AbsHeNe RAG+LoRA (the interesting dataset)

The AbsHeNe LoRA-regression finding is your paper's hook. Lock it in with a proper sweep:

```bash
python scripts/hp_sweep.py \
    --dataset ct \
    --model_path /home/trnhquchuy/testis/models/Med3DVLM-Qwen-2.5-7B \
    --model_type med3dvlm \
    --ct_image_dir /home/trnhquchuy/testis/dataset/abshene_ct_dataset \
    --train_mapping /home/trnhquchuy/testis/splitted_data_id/abshene/train_mapping.json \
    --test_mapping /home/trnhquchuy/testis/splitted_data_id/abshene/test_mapping.json \
    --use_rag --index_path ./output/abshene_faiss_index \
    --encoder_path /home/trnhquchuy/testis/models/DCFormer_SigLIP \
    --top_k 3 \
    --output_root ./output/abshene_sweep_rag \
    --results_csv ./output/abshene_sweep_rag.csv \
    --configs "r=4,dropout=0.1,lr=1e-5;r=4,dropout=0.2,lr=5e-6;r=8,dropout=0.1,lr=1e-5;r=8,dropout=0.2,lr=5e-6;r=16,dropout=0.2,lr=5e-6" \
    --num_epochs 10 \
    --val_ratio 0.125 \
    --seeds 42
```

Expected: ~60 min total. After it finishes:
1. Sort `abshene_sweep_rag.csv` by `best_val_loss` ascending
2. The winner (lowest val loss) is your AbsHeNe RAG+LoRA config for the paper
3. Re-run that exact config with `--seeds 42 1337 2024` to get the 3-seed mean ± std

Same pattern for **LoRA without RAG** (drop `--use_rag` and related args), and same for MasHene_65 (swap to MasHene paths).

### Priority 3 — `top_k` ablation on the winners

Once you have a RAG+LoRA adapter, run `main.py` four times with `--top_k 1`, `--top_k 3`, `--top_k 5`, `--top_k 10` and collect metrics. No retraining needed.

### Priority 4 — ENT port of retrieve-and-echo

Needed for a complete paper table. ENT has a FAISS index already (MedSigLIP). Extend the script to handle ENT format; ~1 hour.

---

## 5. Estimated GPU time budget

Given what we've measured:

| Task | Time | Depends on |
|------|------|------------|
| 1 AbsHeNe RAG+LoRA config, 10 epochs | ~12 min train + 3 min infer | — |
| AbsHeNe sweep (5 configs × 1 seed) | ~75 min | above |
| AbsHeNe winner × 3 seeds | ~45 min | sweep done |
| MasHene same sweep | ~90 min | — |
| ENT sweep (larger data) | 3-5 h per config | dataset size |
| `top_k` ablations (all 3 datasets) | ~30 min total | winners ready |
| Retrieve-and-echo × 3 modes × 3 datasets | <1 h total | trivial |

**Total sweep budget for full paper:** ~15–20 GPU-hours. Spread across a couple of days with overnight runs this is very doable.

---

## 6. Outstanding risks / open items

1. **ENT retrieve-and-echo not yet built.** MedSigLIP + ENT dataset pipeline needs a small adapter in `retrieve_and_echo.py`.
2. **Clinician evaluation** — no infrastructure yet. Recommend sampling 20 predictions and pushing to a Google Form for a radiologist. Mentioned in paper_plan.md.
3. **Bootstrap CI script** not yet built. Low priority, can be 50 lines of pandas + evaluate at the end.
4. **Label-length analysis figure** — specific to AbsHeNe story. Can be generated from the CSVs at writing time.

---

## 7. Commands reference (cheat sheet)

```bash
# ---- sweep CT (template) ----
python scripts/hp_sweep.py --dataset ct \
    --model_path <MED3DVLM_DIR> --model_type med3dvlm \
    --ct_image_dir <CT_ROOT> --train_mapping <TRAIN_JSON> --test_mapping <TEST_JSON> \
    [--use_rag --index_path <FAISS_DIR> --encoder_path <DCFORMER_DIR> --top_k 3] \
    --output_root <OUT> --results_csv <CSV> \
    --configs "r=8,dropout=0.1,lr=1e-5;..." \
    --num_epochs 10 --val_ratio 0.125 --seeds 42

# ---- sweep ENT (template) ----
python scripts/hp_sweep.py --dataset ent \
    --model_path google/medgemma-4b-it \
    --dataset_dir <ENT_ANNOTS> --image_dir <ENT_IMG> --split_dir <ENT_SPLIT> \
    [--use_rag --index_path <FAISS_DIR> --top_k 3] \
    --output_root <OUT> --results_csv <CSV> \
    --configs "r=16,dropout=0.1,lr=5e-5;..." \
    --num_epochs 3 --batch_size 4 --gradient_accumulation_steps 4 \
    --val_ratio 0.1 --seeds 42

# ---- retrieve-and-echo ----
python scripts/retrieve_and_echo.py \
    --mode retrieve_top1 \
    --ct_image_dir <CT_ROOT> --test_mapping <T> --train_mapping <TR> \
    --index_path <FAISS_DIR> --encoder_path <DCFORMER_DIR> \
    --output_dir <OUT>

# random mode skips encoder
python scripts/retrieve_and_echo.py --mode retrieve_random \
    --ct_image_dir ... --test_mapping ... --train_mapping ... \
    --output_dir ... --seed 42
```

---

## TL;DR

✅ **Done:** sweep driver, retrieve-and-echo ablations, unit-tested on AbsHeNe.
🎯 **Biggest finding of the day:** `retrieve_top1` alone scores BLEU 0.253 on AbsHeNe — higher than any VLM method we've tried. The "LoRA hurts, retrieval wins" story is now backed by a clean ablation.
➡️ **Next:** real HP sweep on AbsHeNe (priority 2) while running retrieve-and-echo on MasHene/ENT in parallel.
