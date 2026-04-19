# Research Methodology Guide — Medical Benchmark Paper

Practical checklist for turning the experiments in this repo into a defensible paper. Focus: **avoid the two reasons reviewers most often reject small-data VLM papers** — (1) tuning on test and (2) single-seed comparisons.

---

## 1. Your three datasets at a glance

| Dataset | Modality | Task | N (train / val / test) | Label style |
|---------|----------|------|------------------------|-------------|
| **ENT** | 2D endoscopy | Description of findings | ~1629 / — / 397 | Long, descriptive |
| **MasHene_65** | 3D CT head & neck | Long conclusion | 50 / 5 / 10 | Multi-sentence diagnosis |
| **AbsHeNe** | 3D CT head & neck | Short conclusion (abscess focus) | 40 / (5 from train) / 10 | Single phrase often |

Important asymmetries — these shape what claims you can make:
- **ENT is large enough for standard HP tuning**; statistical tests (paired bootstrap, permutation) are meaningful.
- **MasHene_65 and AbsHeNe have only 10 test samples**. A ±0.01 BLEU difference is **not** evidence. Treat them as case studies / domain-transfer probes, not benchmarks.

---

## 2. The non-negotiable hygiene rules

If you break any of these, expect desk reject or harsh methodology scores.

### Rule 1 — Never touch the test set during development

- Final test-set evaluation happens **once per model/config**, at the very end
- No "looks like rag_lora is lower on test, let me tweak top_k" — that's p-hacking
- If you run test multiple times, you are implicitly tuning on test

### Rule 2 — All HP tuning lives on the validation set

- HP sweep → select winner by **val** metric (BLEU/ROUGE/METEOR/BERTScore or val loss)
- Report the HP search in a supplementary table so reviewers can see you did it properly

### Rule 3 — Report seed variance for small-data experiments

- For MasHene_65 and AbsHeNe: **minimum 3 seeds**, ideally 5
- Report `mean ± std` on test, not a single number
- Why: with n=40 training samples, the train/val split alone can swing test metrics by ±0.02 BLEU

### Rule 4 — Be honest about statistical significance

- For n=10 test samples, report **bootstrap 95% CI** (1000 resamples) alongside point estimates
- State explicitly: "differences within overlapping CIs are not significant"
- Don't hide behind bolding a marginally-higher number

### Rule 5 — Same prompts across conditions

- When comparing RAG vs. no-RAG, everything else must match (model, decoding, max tokens)
- Document *exact* prompts in appendix — reviewers check this

---

## 3. Do I need to tune hyperparameters? Yes — but carefully

### When tuning is required

You **must** search over LoRA HPs if you're claiming "fine-tuning helps/hurts". Without a sweep, reviewers assume your finetune was simply under-tuned and dismiss the result.

### What to sweep (small grid, val-selected)

| HP | Candidates | Reason |
|----|-----------|--------|
| `learning_rate` | 5e-6, 1e-5, 3e-5 | Most impactful for LoRA |
| `lora_r` | 4, 8, 16 | Capacity vs. overfitting trade-off |
| `lora_dropout` | 0.05, 0.1, 0.2 | Regularization |
| `num_epochs` | Fix at 10 with `load_best_model_at_end=True` | Avoid manual early-stopping bias |
| `warmup_ratio` | 0.1 (fixed) | Rarely the bottleneck |

Don't sweep batch size / grad_accum / max_new_tokens unless you suspect compute constraints changed results.

**3 × 3 × 3 = 27 cells is overkill for n=40.** Use a 2-stage strategy:
1. **Stage A — coarse, 1 seed**: pick 4–6 representative cells (e.g., `(r=4, dr=0.1, lr=1e-5)`, `(r=8, dr=0.1, lr=1e-5)`, `(r=8, dr=0.2, lr=3e-5)`, `(r=16, dr=0.1, lr=5e-6)`). Choose winner by **best val loss**.
2. **Stage B — multi-seed retrain**: run the winning config with seeds `{42, 1337, 2024}`. Report mean ± std on test.

### When tuning is *not* required

- **Zero-shot baselines (Direct, RAG-only)**: fix decoding to `do_sample=False, max_new_tokens=256` (matches Med3DVLM's eval_caption). No HP tuning needed, but report decoding config.
- **For your paper's ENT results**: since those are already in the README with a single LoRA config, add one sentence: "HPs chosen on val split from prior work / small search; see supplementary".

---

## 4. RAG: what the reviewers will pick at

### Fair RAG comparisons require

1. **Same retriever across conditions** — you use DCFormer_SigLIP for CT. Don't swap to a different encoder mid-paper.
2. **`top_k` sweep on val** — report `k ∈ {1, 3, 5, 10}`. Pick by val metric.
3. **Exclude self in retrieval** — when building the index over train and querying with a train example (e.g., for RAG-fine-tune training), the query must skip its own index entry. The current `train.py` already does this; make sure you document it.
4. **For RAG + LoRA**: the LoRA must be trained with the RAG prompt format (which `--use_rag` in `train.py` does). Mismatched train-time vs. test-time prompts is a common bug.

### The "is RAG doing the work or is the model?" ablation

This is the #1 ablation reviewers will demand for any RAG paper:

1. **Retrieve-and-echo**: return top-1 retrieved conclusion verbatim, no model
2. **Oracle retrieval**: use the ground-truth label of the most similar *training* case (upper bound on retrieval)
3. **Random retrieval**: replace retrieved conclusions with random training conclusions (lower bound)

If RAG's gain mostly disappears between (1) retrieve-and-echo and your RAG-VLM method, the VLM isn't contributing much and you need to position the paper as "retrieval for medical VQA" rather than "VLM improvements".

---

## 5. Fine-tune: how to report it honestly

On AbsHeNe, **LoRA hurt**. This is a real finding, not a bug — do not hide it. Reviewers appreciate honest negative results when framed correctly.

### Framing options that will pass review

- **"Data-efficiency limit"**: "With n=35 training samples and median conclusion length of 7 words, LoRA fine-tuning with 20M trainable parameters overfits. Retrieval alone outperforms fine-tuning in this regime."
- **"RAG saturates the signal"**: "Because similar training conclusions are retrievable by the pretrained visual encoder, RAG captures most of the available label signal. LoRA adds parameter capacity without adding information."
- **"Label-length sensitivity"**: on MasHene_65 (longer targets) LoRA helps; on AbsHeNe (shorter) it doesn't — this is a quantifiable effect to report.

### What NOT to do

- Don't drop the LoRA row from the table to hide the regression
- Don't quietly swap "best" HP per dataset — same HP search protocol everywhere
- Don't claim "LoRA works" when it doesn't on 1/2 datasets

---

## 6. Statistical reporting template

For each (dataset × method) cell, report:

```
BLEU-1  : 0.106 ± 0.012  (95% CI [0.089, 0.124], n=10, 3 seeds)
ROUGE-1 : 0.131 ± 0.008
METEOR  : 0.186 ± 0.015
BERT-F1 : 0.845 ± 0.005
```

Bootstrap CI script (10 samples × 1000 resamples is ~instant):

```python
import numpy as np, evaluate
bleu = evaluate.load("bleu")
preds, refs = [...], [...]
scores = []
for _ in range(1000):
    idx = np.random.randint(0, len(preds), len(preds))
    s = bleu.compute(predictions=[preds[i] for i in idx],
                     references=[[refs[i]] for i in idx], max_order=1)["bleu"]
    scores.append(s)
print(f"{np.mean(scores):.4f} [{np.percentile(scores,2.5):.4f}, {np.percentile(scores,97.5):.4f}]")
```

### Significance tests

- **Paired bootstrap** across methods on the same test set → reports p-value for method A > method B
- **Permutation test** over predictions (1000 swaps) for the same effect
- Don't use t-test on BLEU — BLEU is not normally distributed

---

## 7. Evaluation metrics: what to trust

| Metric | Trust on n=10? | Trust on n=397? | Note |
|--------|----------------|------------------|------|
| BLEU-1 | ★☆☆ | ★★★ | Unigram precision; fragile on short refs |
| ROUGE-1 | ★☆☆ | ★★★ | F1 on unigrams |
| METEOR | ★★☆ | ★★★ | Handles paraphrase, most forgiving |
| BERTScore-F1 | ★★★ | ★★★ | Contextual; most stable on small n |
| **Clinician rating** | ★★★ | ★★★ | **Strongest signal**, if feasible |

For a medical paper, **one human evaluation by a clinician** (Likert 1–5 for clinical accuracy on all 10+10 test samples) strengthens the paper dramatically and is often *required* for top-tier venues.

---

## 8. The table your paper needs (template)

```
Table 1: Results on CT datasets (mean ± std over 3 seeds; test set, no tuning).
                                MasHene_65                    AbsHeNe
Method              BLEU-1  ROUGE-1  METEOR  BERT-F1 | BLEU-1  ROUGE-1  METEOR  BERT-F1
Direct (zero-shot)  —         —       —       —      |  —       —        —       —
Direct + LoRA       —         —       —       —      |  —       —        —       —
RAG top-3           —         —       —       —      |  —       —        —       —
RAG + LoRA          —         —       —       —      |  —       —        —       —
Retrieve-and-echo   —         —       —       —      |  —       —        —       —    ← key ablation
```

Bold only values that are significantly higher (non-overlapping 95% CIs) than the 2nd-best. If nothing is significantly higher on a column, **bold nothing** for that column.

---

## 9. Common reviewer objections and pre-emptive responses

| Objection | Your pre-emptive defense |
|-----------|--------------------------|
| "Test set too small (n=10)" | Acknowledge in limitations; report 95% CIs; add clinician rating if possible; position as domain-transfer probe |
| "No HP tuning" | Include sweep table in appendix; specify val-based selection protocol |
| "Single seed" | 3 seeds minimum; report std |
| "Cherry-picked prompts" | Lock prompt text, put exact string in appendix |
| "RAG is the only thing working" | Run retrieve-and-echo ablation; report it |
| "No clinician eval" | If you can't add one, acknowledge as explicit limitation and propose it for future work |
| "Why did LoRA hurt on X?" | Explain via label length / training-set size; run a controlled experiment (e.g., same HP, train on 10/20/35 samples, show curve) |
| "Med3DVLM weights are unmodified?" | Yes; you used the merged HF checkpoint. State this. |

---

## 10. Concrete next steps for your paper

### Minimum viable experiments (prioritized)

1. **HP sweep** on MasHene_65 and AbsHeNe (val-selected) — 4-6 configs × 1 seed each
2. **Multi-seed retrain** of winner per (dataset, method) — 3 seeds
3. **Ablation: `top_k ∈ {1, 3, 5, 10}`** on RAG (val-selected) — 4 configs × 1 seed
4. **Retrieve-and-echo baseline** — zero compute cost, huge reviewer value
5. **95% bootstrap CIs** on final test metrics
6. **Document exact prompts** used at train and test time
7. *(Recommended)* Clinician rating on test samples — even a single radiologist strengthens the paper

### Nice-to-have (time-permitting)

- Label-length vs. fine-tune-gain curve (MasHene vs. AbsHeNe as data points; ideally also synthetic ablation)
- Random-retrieval lower bound
- Same-encoder vs. different-encoder ablation (DCFormer_SigLIP vs. e.g., BiomedCLIP for CT)

### Anti-patterns to avoid

- ❌ "We used LoRA r=8 because it worked best" (without reporting the sweep)
- ❌ "Our method improves BLEU by +0.02" (with no CI, no significance)
- ❌ "We tuned on the test set for the best results" (yes, reviewers will catch this)
- ❌ Dropping negative results from tables
- ❌ "RAG helps" as the only claim — ablate what RAG contributes

---

## 11. How this repo supports the methodology

| Need | Where |
|------|-------|
| HP sweep infrastructure | `scripts/hp_sweep_ct.py` (to be created) |
| Per-sample test outputs | `--output_dir` saves JSON per sample for later bootstrap |
| Multi-seed training | `--seed` flag already in `train.py` |
| Best-val-loss checkpoint | `load_best_model_at_end=True` (already set in trainer) |
| Val split | `--val_ratio` with seeded random (abshene), hardcoded IDs (MasHene_65) |
| RAG fine-tune with correct prompt | `--use_rag` flag matches train-time and inference-time prompt |

---

## TL;DR — five sentences for your defense

> We report all numbers as mean ± std over 3 seeds on a held-out test set never used for tuning.
> Hyperparameters were selected on the validation split via a documented grid (see Appendix A).
> For small-test evaluations (n=10) we report 95% bootstrap confidence intervals and do not claim significance between overlapping CIs.
> We include a retrieve-and-echo ablation to isolate the contribution of the VLM beyond retrieval.
> When fine-tuning degrades performance, we report it as a finding and analyze it, rather than omitting the configuration.
