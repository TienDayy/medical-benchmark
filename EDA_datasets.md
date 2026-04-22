# Exploratory Data Analysis — 3 Medical Benchmarks

For the paper: understand each dataset's size, label characteristics, and potential issues that affect baselines.

---

## 1. Summary table (at-a-glance)

| Property | **ENT** | **MasHene_65** | **AbsHeNe** |
|----------|:-:|:-:|:-:|
| Modality | 2D endoscopic image (PNG) | 3D CT volume (NRRD) | 3D CT volume (NRRD) |
| Anatomy | Ear / Nose / Throat / Vocal cords | Head & Neck | Head & Neck (abscess-focused) |
| Train / Val / Test | 1620 / — / 397 | 50 / 5 / 10 | 35 / 5 / 10 |
| **Test set too small?** | OK (n=397) | **Yes (n=10)** | **Yes (n=10)** |
| Median label tokens | **5** (very short) | 12 | 11 |
| Mean label tokens | 7.9 | 13.8 | 13.7 |
| Unique train labels | **37.9 %** (614 / 1620) | 100 % (55 / 55) | **97.5 %** (39 / 40) |
| Test labels verbatim in train | **66.8 %** 🚨 | 0.0 % ✓ | 0.0 % ✓ |
| Label language | English (native) | Vietnamese → English (translated) | Vietnamese → English (translated, cleaned) |
| Vocabulary size (train) | 312 | 218 | 187 |
| Test OOV words | 21 (6.7 % of test vocab) | 10 (15 %) | 20 (30 %) |
| Avg max-Jaccard (test vs train) | — | 0.462 | 0.385 |

---

## 2. ENT — the big but lexically-redundant benchmark

### 2.1 Size & split

| Split | Count | Breakdown |
|-------|:-:|-----------|
| Train | 1620 | ear=383, nose=752, throat=110, vc=375 |
| Test | 397 | ear=107, nose=170, throat=27, vc=93 |

- Image-level split is **clean** (0 overlap between train and test PNG paths).
- Organ ratios are consistent between train/test → no systematic split bias.

### 2.2 Label characteristics (⚠️ major issues)

- **Extremely short labels.** Median = 5 tokens, mean = 7.9. Many cases are a single word ("normal") or 2-3 words ("septal deviation"). Metrics like BLEU / ROUGE over such short targets are fragile — one wrong word drops BLEU by 30 %.
- **Heavy label duplication within train.** Only 37.9 % of the 1620 train labels are unique. The top-5 frequencies:
  | Count | Label |
  |:-:|-------|
  | 534 | "normal" |
  | 46 | "septal deviation" |
  | 33 | "superior septal deviation" |
  | 30 | "a spur on the septum" |
  | 29 | "edema of the arytenoid cartilages" |
  - 33 % of all train labels are the single word "normal". A model that always predicts "normal" would hit ~33 % on train and ~33 % on test.
- **Test labels appear verbatim in train in 66.8 % of cases.** This is not image-level leakage (images are disjoint) but **label-level redundancy**: the same descriptive phrase is reused across many patients.
- **37.5 % of test labels (149 / 397) have fewer than 3 tokens.** These are trivially predictable by frequency (e.g., "normal", "hyperemia").
- **Low vocabulary.** 312 unique train words, only 21 OOV at test time → essentially a closed-vocab task.

### 2.3 Implication for baselines

| Baseline effect | Why |
|-----------------|-----|
| `retrieve_oracle` hits BLEU 0.93 | With 66.8 % verbatim overlap, the oracle almost always finds an exact-match training string |
| `retrieve_top1` hits BLEU 0.40 | Strong embedding retrieval finds a nearly-identical training label ~40 % of the time |
| Direct + LoRA hits BLEU 0.42-0.48 | Model memorizes frequent labels → hits them by majority prediction |
| **All BLEU / ROUGE numbers are inflated** | Any lexically-memorizing model gets high scores regardless of visual reasoning |
| **BERTScore (0.87-0.91) is the more honest metric** | Contextual-embedding similarity, less sensitive to exact-phrase memorization |
| **All methods uniformly affected** → relative comparison between methods remains fair |

### 2.4 What to report in the paper

> "The ENT benchmark has natural label redundancy: 66.8 % of test descriptions appear verbatim in the training set and the 5 most common labels account for 41 % of all training samples. This makes ENT a **retrieval-friendly** benchmark: all methods benefit uniformly from this property. We use BERTScore as the primary metric for method comparison on ENT, and report BLEU / ROUGE with explicit acknowledgement that they reflect memorization of common patterns rather than open-vocabulary generation."

---

## 3. MasHene_65 — clean but tiny CT dataset

### 3.1 Size & split

- Total: 65 patients (50 train + 5 val + 10 test) — **extremely small**
- Volumes: NRRD, variable D × 512 × 512 (int16 HU values, resized to 128 × 256 × 256 by preprocessing)

### 3.2 Label characteristics

- Median 12 tokens, mean 13.8. Multi-sentence conclusions like "Lesion in the left parotid gland, suggestive of a cyst with old internal hemorrhage."
- **100 % unique descriptions in both train and test** — every case has a distinct conclusion.
- **0 % verbatim overlap** with train ✓ (clean label-level split).
- **Avg max Jaccard 0.462** between any test sample and its closest-word-overlap train sample → roughly half the words on average appear in some training case, but no exact copy.
- Labels translated from Vietnamese. Some clinical nuance may have been lost; we cleaned `�` and stray `?` from CSV encoding artifacts (representing lost `×` characters in measurements like "37 × 29 mm").

### 3.3 Issues / challenges

| Challenge | Impact |
|-----------|--------|
| **n_test = 10** | Any single-sample metric contributes 10 % of the score → huge variance. Need 95 % bootstrap CI; even then widths are 0.05-0.10 on BLEU |
| **n_train = 50** | Below the 1200-2500 sweet spot for LoRA. High seed-to-seed variance; one seed already showed semantic drift |
| **Vietnamese → English translation** | Translation quality not independently validated |
| **High label diversity + small train** | Hard for fine-tuning: no label pattern appears often enough to memorize → real visual reasoning required, but only 50 samples to learn from |

### 3.4 What to report

> "MasHene_65 is a strict domain-probe benchmark (n=10 test) with fully unique labels in both splits (0 % verbatim overlap). The small training set (n=35 after val split) makes fine-tuning unstable; we observed semantic drift in 1 of 3 seeds. Results are reported with 95 % bootstrap CIs but should be interpreted as directional."

---

## 4. AbsHeNe — tiny CT, short labels, abscess-focused

### 4.1 Size & split

- Total: 50 patients (35 train + 5 val + 10 test)
- Volumes: NRRD stacked from PNG slices by `scripts/preprocess_abshene.py`. uint8 grayscale, variable D × 512 × 512

### 4.2 Label characteristics

- Median 11 tokens, mean 13.7 — similar length to MasHene, slightly shorter.
- Top-3 train labels have frequency **(2, 1, 1)** — labels are almost entirely unique (39 / 40 unique).
- **0 % verbatim overlap** between test and train ✓
- **Avg max Jaccard = 0.385** — lower than MasHene (0.462), meaning test labels share fewer words with any train sample. Harder retrieval.
- **High OOV rate (30 % of test vocab not in train)** — many test-specific words. This is larger than MasHene's 15 % and makes retrieval less effective.

### 4.3 Issues / challenges

| Challenge | Impact |
|-----------|--------|
| **n_train = 35 after val split** | Smallest of the three; most vulnerable to overfitting |
| **Highest OOV (30 %)** | Retrieval on this dataset benefits less from the training label vocabulary — **this is the dataset most friendly to generation-based methods in principle**, but… |
| **…yet retrieval still wins** | Our experiments show `retrieve_top1` BLEU 0.25 vs VLM+LoRA BLEU 0.12 → even with harder retrieval, VLM generation on 35 samples is worse |
| **Very short labels (single-phrase diagnoses)** | 1-phrase outputs → BLEU becomes binary (match / no-match). BERT-F1 more informative |
| **Domain-biased** (abscess-focused) | Labels are topically similar; the variance is in anatomical location |

### 4.4 What to report

> "AbsHeNe probes the extreme small-data regime (n=35 train) with labels that are both unique (0 % verbatim overlap) and high-OOV (30 % of test vocab not in train). It complements MasHene_65 as a second small-CT benchmark."

---

## 5. Cross-dataset comparison

### 5.1 Dataset regimes

| Dimension | ENT | MasHene | AbsHeNe |
|-----------|-----|---------|---------|
| Data scale | **Large** | **Tiny** | **Tiny** |
| Label redundancy | **Extreme (66.8 % verbatim)** | None | None |
| Label length | **Short (5 tok)** | Medium (12) | Medium (11) |
| Retrieval-friendly? | Very (oracle 0.93) | Moderate (oracle 0.47) | Moderate (oracle 0.40) |
| Fine-tune-friendly? | Yes (n=1620) | No (n=50) | No (n=35) |
| OOV rate | 6.7 % | 15 % | 30 % |

### 5.2 What each dataset contributes to the paper narrative

| Dataset | Contribution |
|---------|--------------|
| **ENT** | "Big-data, redundant-label regime" — shows where VLM fine-tuning works AND retrieval trivially works |
| **MasHene_65** | "Small-data, medium-label regime" — shows where retrieval dominates VLM fine-tuning by 2× BLEU |
| **AbsHeNe** | "Smallest-data, high-OOV regime" — shows the pattern reproduces even when retrieval is harder |

### 5.3 Metrics guidance

| Metric | ENT | MasHene | AbsHeNe |
|--------|:-:|:-:|:-:|
| BLEU | ⚠️ inflated by redundancy | fragile (n=10) | fragile (n=10) |
| ROUGE-1 | ⚠️ same concerns | fragile | fragile |
| METEOR | relatively robust | fragile | fragile |
| **BERTScore** | **recommended primary** | **recommended primary** | **recommended primary** |
| Bootstrap 95 % CI | useful (tight) | **required** (wide CI disclosure) | **required** |

---

## 6. Risks to disclose as limitations

1. **ENT label redundancy (66.8 % verbatim)** — absolute scores reflect memorization; use BERTScore for method comparison.
2. **ENT 33 % of train labels are "normal"** — class imbalance; a majority classifier hits 33 %.
3. **MasHene & AbsHeNe n_test = 10** — positioned as domain-transfer probes, not benchmarks.
4. **CT label translation (VI→EN)** — not independently validated; encoding artifacts were cleaned but translation quality wasn't.
5. **AbsHeNe OOV 30 %** — retrieval has an inherent ceiling lower than ENT (less lexical overlap to exploit).
6. **No clinician evaluation** on any dataset — proposed future work.

---

## 7. Recommended paper analysis additions

| Figure / table | Purpose |
|----------------|---------|
| Dataset card table (above) | One-slide summary for reviewers |
| **BLEU vs. "label verbatim %" scatter** | Shows all VLM methods get similar BLEU margin OVER retrieve_top1 regardless of dataset redundancy — method gap is small vs retrieval gap is huge |
| Label-length distribution plot | Justifies why BERTScore is used for short-label datasets |
| Per-organ / per-label-bucket breakdown on ENT | Shows VLM methods help more on long/rare labels than on "normal" |

---

## 8. TL;DR for the paper

- **ENT** is a large but retrieval-saturated benchmark — 66.8 % of test labels are verbatim in train. All methods scoring high BLEU here is partly label memorization. Use BERTScore.
- **MasHene_65** and **AbsHeNe** are clean but tiny (n_test=10). Use bootstrap CI. Position as domain probes, not benchmarks.
- The main finding "retrieval dominates VLM on small data" holds cross-dataset because it's the small-data regime, not redundancy, that drives it.
