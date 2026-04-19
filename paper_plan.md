# Paper Plan — Step-by-step Roadmap to Submission

Target: high-rank Scopus conference (MICCAI-style rigor).
Scope: **Direct / LoRA / RAG / RAG+LoRA** across 3 datasets (ENT, MasHene_65, AbsHeNe).
KG baselines explicitly excluded for now.

---

## 0. What's already done

| Dataset | Direct | LoRA | RAG | RAG+LoRA | Notes |
|---------|:-:|:-:|:-:|:-:|-------|
| ENT (397 test) | ✅ | ✅ | ✅ | ✅ | Single-seed, single HP config |
| MasHene_65 (10 test) | ✅ | ✅ | ✅ | ✅ | Single-seed, single HP config |
| AbsHeNe (10 test) | ✅ | ✅ | ✅ | ✅ | Single-seed, single HP config |

**What's missing for a high-rank venue:**
1. HP sweep documented for each dataset (val-selected)
2. Multi-seed runs (≥3) for statistical variance
3. Bootstrap 95% CI on test metrics
4. **Retrieve-and-echo** ablation (critical for RAG papers)
5. `top_k` ablation (k ∈ {1, 3, 5, 10})
6. Consistent val split documentation
7. Prompt text frozen in appendix
8. (Recommended) one-radiologist rating on small-test datasets

---

## 1. Overall timeline (estimate)

Assuming 1 GPU, the full plan is roughly **5–7 days** of GPU time, spread over **2–3 weeks** of writing and analysis.

| Phase | Days | Description |
|-------|------|-------------|
| Phase A — HP sweep | 2–3 | Per-dataset HP sweep + winner selection |
| Phase B — Multi-seed | 2–3 | Re-train winners × 3 seeds; inference |
| Phase C — Ablations | 1 | Retrieve-and-echo, top-k sweep |
| Phase D — Statistics | 0.5 | Bootstrap CIs, significance tests |
| Phase E — Clinician eval | ongoing | 20 samples (10+10 CT test), 1 radiologist |
| Phase F — Writing | 7–10 | Draft, iterate, appendix, camera-ready |

---

## 2. Dataset-by-dataset checklist

### 2.1 ENT (n_test=397)

Big enough for standard methodology. **This is your strong-signal dataset — make it the paper's main table.**

**Current state:** 4 methods × 1 seed on README.

**Steps to finish:**

1. **HP sweep on LoRA only** (RAG doesn't add HP beyond top_k). Use a held-out 10% val split from train.
   ```bash
   # Example (you already have ENT train.py working)
   python -m baselines.finetune_lora.train \
       --dataset ent --model_path google/medgemma-4b-it \
       --dataset_dir ../dataset --image_dir ../ent_images --split_dir ../splitted_data_id \
       --val_ratio 0.1 --seed 42 \
       --output_dir ./output/ent_lora_sweep/r{R}_dr{D}_lr{LR} \
       --lora_r {R} --lora_dropout {D} --learning_rate {LR} \
       --num_epochs 10 --batch_size 4 --gradient_accumulation_steps 4 \
       --report_to none
   ```
   Grid (stage A, 1 seed each):
   - `(r=8, dr=0.05, lr=2e-4)` — your current config
   - `(r=8, dr=0.1, lr=1e-4)`
   - `(r=16, dr=0.05, lr=2e-4)`
   - `(r=16, dr=0.1, lr=5e-5)`
   - `(r=32, dr=0.1, lr=5e-5)`

   Selection: best val loss. Log all 5 runs into a sweep CSV.

2. **Pick winner → run 3 seeds** `{42, 1337, 2024}`. Inference on test for each seed. Aggregate mean ± std.

3. **Do the same for RAG+LoRA** (with `--use_rag`). One caveat: the top_k used at train must match inference. Fix `top_k=3` for the sweep; do separate `top_k` ablation later.

4. **`top_k` ablation for RAG** (zero-shot, no retraining needed):
   - Run `top_k ∈ {1, 3, 5, 10}` on test with fixed LoRA adapter
   - Pick the best by val, report test

5. **Retrieve-and-echo ablation**: use the retrieval index, but return **top-1 retrieved description verbatim** without calling the VLM. Compute BLEU/ROUGE/METEOR/BERTScore on that text vs. ground truth.

6. **Output:** single CSV `ent_final.csv` with columns:
   `(method, seed, bleu, rouge1, meteor, bert_f1)`. This will drive all paper numbers.

---

### 2.2 MasHene_65 (n_test=10)

Small, but the interesting positive-result dataset where RAG+LoRA won.

**Current state:** 4 methods × 1 seed on README (BLEU=0.104 for RAG+LoRA).

**Steps to finish:**

1. **HP sweep for LoRA** using your existing val IDs:
   - 4 configs in stage A (same grid as ENT, scaled-down epochs)
   - Selection by val loss (val = 5 hardcoded MasHene IDs)

2. **Multi-seed (3 seeds) retrain** of winner. With n=50, random shuffling within train doesn't help (val IDs are fixed) — instead vary `--seed` which affects LoRA init and data order.

3. **`top_k ∈ {1, 3, 5, 10}` ablation on val**, then single test run.

4. **Retrieve-and-echo ablation** (same procedure as ENT).

5. **Output:** `mashene_final.csv`.

---

### 2.3 AbsHeNe (n_test=10)

Small, and the "honest" dataset where LoRA regressed. **Do NOT hide this.** It makes the paper stronger.

**Current state:** 4 methods × 1 seed.

**Steps to finish:**

1. **HP sweep for LoRA** (random 35/5 val split, `seed=42`):
   - 4–5 configs specifically designed to **reduce overfitting**:
     - `(r=4, dr=0.1, lr=1e-5)` — smallest capacity
     - `(r=4, dr=0.2, lr=1e-5)` — add dropout
     - `(r=8, dr=0.2, lr=1e-5)` — current baseline + more dropout
     - `(r=8, dr=0.1, lr=5e-6)` — slower learning
     - `(r=16, dr=0.2, lr=5e-6)` — larger rank + aggressive regularization
   - `num_epochs=10` with `load_best_model_at_end=True`

2. **Multi-seed (3 seeds)** retrain of winner.

3. **`top_k` ablation** (same).

4. **Retrieve-and-echo** (same).

5. **Label-length analysis** (paper gold): report average #tokens in ground truth per dataset, hypothesize that LoRA's benefit correlates with target length. Add a small scatter plot or table.

---

## 3. Mandatory ablations for all datasets

Every dataset in the paper must have:

| Ablation | Why | Cost |
|----------|-----|------|
| Retrieve-and-echo (top-1) | Isolates VLM contribution | ~1 min (no GPU) |
| `top_k ∈ {1,3,5,10}` | Shows retrieval sensitivity | 4× inference runs |
| Random retrieval | Lower bound | 1× inference run |
| Seed variance (3 seeds) | Statistical honesty | 3× train + inference |

Optional but strongly recommended:
- Same prompt, different encoder (MedSigLIP for ENT vs. DCFormer_SigLIP for CT — already in the design; document it)
- Zero-shot prompt sensitivity: run 3 prompt variants on direct to show robustness

---

## 4. Statistical reporting protocol

### Per cell (dataset × method)

```
BLEU-1  : 0.106 ± 0.012   95% CI [0.089, 0.124]
ROUGE-1 : 0.131 ± 0.008   95% CI [0.115, 0.148]
METEOR  : 0.186 ± 0.015
BERT-F1 : 0.845 ± 0.005
```

- `mean ± std` from **3 seeds**
- 95% CI from **paired bootstrap over test samples** (1000 resamples), using the seed-averaged predictions OR the pooled predictions from all seeds

### Main comparison table

- Bold only values where the 95% CI does **not overlap** with the 2nd-best
- Mark with † any value where the CI overlaps with at least one other method in the same column (i.e., not significant)
- Use **paired bootstrap test** for p-values (method A > method B on same test set)

### Anti-patterns (don't do)

- No CI, no std, just a single number
- Bolding whatever is numerically highest
- Using t-test on BLEU (non-normal)
- Different seeds per method (paired methods must share seeds)

---

## 5. Writing structure

### Recommended paper sections

1. **Introduction** — motivate medical VLM reporting; 3-dataset contribution; honest result on fine-tuning limits
2. **Related Work** — Med3DVLM, MedSigLIP, M3D-CLIP, RAG for medical imaging, fine-tune vs. retrieval
3. **Method** —
   - Shared model backbone (Med3DVLM / MedGemma)
   - Shared LoRA recipe
   - Shared RAG pipeline (retriever, top-k, prompt)
   - Per-dataset adaptations (NRRD preprocessing for CT, PIL for ENT)
4. **Experiments** —
   - Datasets (table)
   - HP protocol (explicit)
   - Metrics (BLEU, ROUGE, METEOR, BERTScore, optional clinician)
5. **Results** —
   - Main table (3 datasets × 4 methods + retrieve-and-echo)
   - Ablations: `top_k`, random retrieval, label-length
   - Qualitative examples (2-3 good, 2-3 failure cases)
6. **Discussion** — **data-efficiency vs retrieval finding**; when to RAG vs fine-tune
7. **Limitations** — small test set, single-model, single-clinician (if applicable), Vietnamese→English translation artifacts
8. **Conclusion**
9. **Appendix** — exact prompts, full HP sweep table, per-sample predictions link, seed details

### Killer contributions to position

Top-tier venues want novelty, not just benchmarking. Frame one of these as the main contribution:

1. **Empirical**: "On small medical datasets (n<100), retrieval outperforms fine-tuning; the crossover depends on label length / training-set size."
2. **Methodological**: "A unified RAG+LoRA pipeline for 2D and 3D medical VLMs, plug-and-play across encoders (MedSigLIP / DCFormer_SigLIP)."
3. **Benchmarking**: "Three complementary medical-VLM benchmarks covering modality (2D/3D), label length, and data scale, with reproducible preprocessing."

Pick ONE primary contribution and state it in the abstract's first 2 sentences.

---

## 6. Clinician evaluation (highly recommended)

**Minimum viable**: one radiologist rates 20 samples (10 MasHene test + 10 AbsHeNe test) on a 1–5 Likert scale for clinical correctness. Compare methods pairwise.

**Why**: medical VLM venues increasingly require this. Absence = expected reviewer concern.

**How to make it lightweight**:
- One radiologist, 20 samples, ~30 min of their time
- Randomize method/sample order, blind
- Report mean Likert per method + inter-sample variance

If clinician eval is impossible, explicitly list it as a limitation and propose it as future work. Do **not** silently omit.

---

## 7. Reproducibility checklist (appendix)

- [ ] Code repo URL (link to this medical-benchmark)
- [ ] Model checkpoints (HF paths)
- [ ] Exact dependency versions (requirements.txt)
- [ ] Data preprocessing scripts (`scripts/preprocess_abshene.py`, etc.)
- [ ] Random seeds (42, 1337, 2024)
- [ ] Exact CLI commands per experiment in a single `run_all.sh`
- [ ] Per-sample test predictions (anonymized) available on request

---

## 8. Risk register

| Risk | Mitigation |
|------|------------|
| n=10 test too small for CT datasets | Position as "small-data domain study"; add bootstrap CIs; add clinician eval |
| LoRA regressed on AbsHeNe | Report honestly, analyze, frame as novel finding |
| Reviewer asks for ablation not done | Run retrieve-and-echo and random-retrieval proactively |
| Results on ENT don't beat prior work | Claim #1 is the empirical finding, not SOTA — then SOTA-or-not matters less |
| Translation artifacts in Vietnamese→English conclusions | Use cleaned CSV (already done); document cleaning in appendix |
| Med3DVLM prompt format mismatch | Already solved; document exact prompt in appendix |

---

## 9. Suggested execution order (operational)

Do this sequentially to minimize wasted compute:

1. **Day 1 — Infrastructure**
   - Build the sweep script (`scripts/hp_sweep_ct.py`) for CT datasets
   - Build a parallel ENT sweep launcher
   - Build retrieve-and-echo + random-retrieval mini-script
   - Unit-test on 2 configs × 1 epoch to validate

2. **Day 2 — Sweep, AbsHeNe first (smallest)**
   - Run 5-config × 1-seed HP sweep on AbsHeNe (direct LoRA and RAG+LoRA)
   - Pick winners by val loss
   - Kick off winner × 3 seeds

3. **Day 3 — Sweep, MasHene**
   - Same sweep on MasHene
   - Kick off winner × 3 seeds

4. **Day 4 — ENT sweep**
   - ENT sweep (larger dataset, each config takes longer)
   - Kick off winner × 3 seeds

5. **Day 5 — Ablations + statistics**
   - `top_k` sweep on all 3 datasets
   - Retrieve-and-echo on all 3
   - Bootstrap CIs and paired significance

6. **Day 6 — Clinician eval prep** (parallel)
   - Sample 20 test predictions, format for radiologist
   - Deploy rating form (Google Forms / simple CSV)

7. **Days 7–14 — Writing**
   - Draft methods + results
   - Iterate ablations as needed
   - Finalize appendix

8. **Days 15–20 — Review, polish, submit**

---

## 10. Minimum vs. ideal submission

### Minimum viable (will be reviewed seriously)

- All 3 datasets, 4 methods each
- Single seed but HP swept
- 95% CI on test metrics
- Retrieve-and-echo ablation
- Clean appendix with prompts + HPs

### Ideal (strong paper)

- All of the above +
- 3 seeds with mean ± std
- `top_k` ablation
- Random-retrieval baseline
- Label-length analysis
- One-radiologist evaluation
- Qualitative examples (success + failure)

### Unacceptable (high reject risk)

- No HP sweep
- Test set used to select configs
- Single seed, bolded numbers, no CIs
- LoRA regression hidden / omitted
- No ablation of what RAG contributes

---

## 11. One-page "reviewer rebuttal preparedness" card

Print this, tape it to your monitor.

```
Q: How did you choose HPs?
A: Grid search on a held-out validation split; winner by val loss.
   Full grid in Appendix A.

Q: How many seeds?
A: 3 seeds per (dataset, method). Mean ± std in Table 2.
   Table 3 has 95% bootstrap CIs.

Q: Why is n=10 acceptable for CT datasets?
A: We position these as domain-transfer probes, not benchmarks.
   We report CIs and a clinician evaluation to compensate.

Q: What does RAG actually contribute over retrieval alone?
A: See retrieve-and-echo ablation (Table 4). The VLM adds
   +X BLEU and +Y clinician-rating points over top-1 echo.

Q: Why did LoRA hurt on AbsHeNe?
A: Label length: AbsHeNe median is 7 tokens vs MasHene's 28.
   With 35 training examples × short targets, LoRA overfits.
   See Figure 3 (label-length vs. fine-tune gain).

Q: Is the Vietnamese→English translation quality OK?
A: We cleaned the CSV encoding (Appendix B). Translations
   were produced by [specify method]. We flag this as a
   limitation and propose native-language eval as future work.
```

---

## TL;DR

**You need 3 things before submitting:**
1. **HP sweep table** per dataset (shows you tuned on val, not test)
2. **Multi-seed mean ± std + 95% CIs** (shows statistical rigor)
3. **Retrieve-and-echo ablation** (the #1 missing ablation in RAG papers)

The rest is writing. The results you already have — especially the "LoRA hurts on AbsHeNe" finding — are **paper-worthy**; you just need to dress them properly.
