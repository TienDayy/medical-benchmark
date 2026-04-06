# Why Adding KG Did Not Improve Over RAG+LoRA — Detailed Analysis

## Summary

RAG+LoRA (#4) achieves BLEU=0.484. Adding KG triples to the prompt consistently made results worse:
- RAG+KG Pattern A + LoRA (#10): BLEU=0.414 (-14.5%)
- RAG+KG Pattern B + LoRA (#12): BLEU=0.429 (-11.4%)

This document explains the specific reasons based on analysis of predictions, prompts, and KG content.

---

## Problem 1: KG Causes Massive False "Normal" Predictions (Pattern A)

**The most damaging issue.** Row 10 (RAG+KG Pattern A + LoRA) produces **84 false "normal" predictions** where the ground truth is abnormal and RAG+LoRA correctly predicted abnormal findings.

Examples:
```
GT:     the tympanic membrane is intact but slightly thickened, the cone of light is visualized
RAG:    the tympanic membrane is intact but slightly thickened posteriorly, the cone of light is not visualized
RAG+KG: normal

GT:     edema of the arytenoid cartilages and interarytenoid area
RAG:    edema of the arytenoid cartilages, ventricular obliteration
RAG+KG: normal

GT:     the external auditory canal is slightly erythematous, the tympanic membrane is intact with accentuated capillary network
RAG:    the external auditory canal is erythematous, the tympanic membrane is intact but slightly thickened posteriorly
RAG+KG: normal
```

**Why this happens:** The KG triples list what findings are "common" for an organ with frequency counts (e.g., `tympanic membrane is commonly: intact (202x)`). The most frequent finding for ear is "intact" (202x) — because most tympanic membranes are intact even in abnormal cases. The model sees these high-frequency "normal-looking" triples and gets biased toward predicting normal, overriding the visual evidence from the image and the RAG descriptions.

**Evidence:** The prediction length confirms this — Row 10 average prediction length is **28 characters** (essentially just "normal"), compared to 49 chars for RAG+LoRA and 54 chars for ground truth.

| Method | Avg prediction length | False "normal" count |
|--------|----------------------|---------------------|
| RAG+LoRA (#4) | 49 chars | 0 |
| RAG+KG+LoRA Pattern A (#10) | 28 chars | 84 |
| RAG+KG+LoRA Pattern B (#12) | 56 chars | 7 |

Pattern B (#12) has far fewer false normals (7 vs 84) because the draft in Pass 1 already describes abnormal findings, so the refine prompt anchors the model on those findings.

---

## Problem 2: Cross-Organ Contamination in "General" Triples

The KG has 1,245 triples tagged as "general" (not assigned to a specific organ). When querying for any organ, these "general" triples are included. Many of them contain **wrong-organ anatomy**:

For example, when querying for **ear**, the top-10 KG triples include:
```
[202x] tympanic membrane -> intact          [ear]     ← correct
[166x] tympanic membrane -> thickened        [ear]     ← correct
...
[ 20x] nose-left -> septal deviation         [general] ← WRONG ORGAN
[ 17x] nose-right -> superior septal deviation [general] ← WRONG ORGAN
[ 16x] nose-left -> superior septal deviation  [general] ← WRONG ORGAN
```

22 "general" triples contain nose/septum anatomy that leaks into ear, vc, and throat queries. This confuses the model — it sees nose-related findings in an ear image prompt.

Similarly for **vc** (vocal cord) queries:
```
[127x] arytenoid cartilages -> edema         [vc]      ← correct
...
[ 20x] nose-left -> septal deviation         [general] ← WRONG ORGAN
[ 17x] nose-right -> superior septal deviation [general] ← WRONG ORGAN
```

---

## Problem 3: KG Triples Are Redundant With RAG

The KG `HAS_FINDING` triples (1,402 out of 2,959 total) are essentially a frequency table of anatomy-finding pairs extracted from the same training set that RAG retrieves from.

When RAG retrieves 3 similar ear images, their descriptions might be:
```
[Case 1] the tympanic membrane is intact but slightly thickened, the cone of light is not visualized
[Case 2] the tympanic membrane is intact but thickened posteriorly, the cone of light is visualized
[Case 3] the external auditory canal is erythematous
```

The KG triples for ear say:
```
- tympanic membrane is commonly: intact (202x)
- tympanic membrane is commonly: thickened (166x)
- cone of light is commonly: not visualized (51x)
```

The KG triples are a **lossy, decontextualized summary** of what RAG already provides in full natural language. The RAG descriptions show findings in context (which findings co-occur in the same image), while KG triples show them in isolation.

The model already learned from RAG fine-tuning to use the retrieved descriptions effectively. Adding KG triples on top provides no new information — only noise.

---

## Problem 4: KG Triples Lack the Output Format

RAG descriptions are in the **exact same format** as the expected output:
```
the tympanic membrane is intact but slightly thickened
the cone of light is not visualized
```

KG triples are in a different format:
```
- tympanic membrane is commonly: thickened (166x in training data)
- tympanic membrane is often modified by: slightly (104x)
```

The model must mentally "translate" KG format into output format. RAG requires no translation — it's already in the target format, and the model can directly adapt phrasing from retrieved examples.

---

## Problem 5: KG SUGGESTIVE_OF/SITE_OF Are Not Useful for This Task

The textbook-derived triples (464 SUGGESTIVE_OF, 262 SITE_OF) provide clinical diagnostic knowledge:
```
perforated -> SUGGESTIVE_OF -> cholesteatoma
cholesteatoma -> SITE_OF -> tympanic membrane
```

But the task is **description generation**, not **diagnosis**. The model needs to describe what it sees ("the tympanic membrane is perforated"), not diagnose what disease it suggests. The diagnostic triples are irrelevant to the output and only add prompt length.

---

## Problem 6: Longer Prompt Dilutes Image Attention

The KG context adds ~650 characters to the prompt. Combined with RAG (~300 chars) and instructions (~400 chars), the total prompt becomes ~1,350 chars. For vision-language models, longer text prompts can reduce the attention weight given to the image — the very thing the model needs to describe.

| Prompt type | Approx. length |
|-------------|---------------|
| Direct Inference | ~400 chars |
| RAG only | ~700 chars |
| KG only | ~1,050 chars |
| RAG + KG | ~1,350 chars |

---

## Why Pattern B (#12) Is Better Than Pattern A (#10)

Pattern B (0.429) partially avoids Problems 1 and 2 because:

1. **Draft anchoring**: Pass 1 generates a draft from the image. The refine prompt includes this draft, which anchors the model on actual visual findings. This prevents the false "normal" problem (7 cases vs 84).

2. **Entity-specific retrieval**: Instead of dumping all organ-level triples, Pattern B queries only for entities found in the draft. If the draft mentions "arytenoid cartilages" and "edema", the KG returns triples specifically about those entities — not irrelevant nose triples.

3. **Still worse than RAG+LoRA**: Because the second pass still adds KG format text that the model doesn't benefit from, and the two-pass process can sometimes "second-guess" correct findings from the draft.

---

## Conclusions

1. **RAG is sufficient for this task.** The training set descriptions contain all the information needed — anatomy-finding co-occurrences, output format examples, and organ-specific patterns. KG is a lossy restructuring of the same information.

2. **KG is valuable when RAG is not available** — e.g., if you have textbooks but no annotated training data. In that case, KG provides structured medical knowledge that a base model doesn't have.

3. **The "normal" bias from frequency-based KG triples is the primary failure mode.** If addressing this (e.g., filtering out status/normality triples, not showing frequency counts), Pattern A + LoRA could improve.

4. **Cross-organ contamination in "general" triples needs fixing.** Better organ tagging during entity resolution would prevent nose triples from appearing in ear prompts.

5. **For future work**: KG might help more with a **classification/verification task** rather than generation — e.g., "is this finding clinically plausible?" or "what disease should be considered?". These align with what SUGGESTIVE_OF/SITE_OF triples actually provide.
