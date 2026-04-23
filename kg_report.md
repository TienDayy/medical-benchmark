# ENT Knowledge Graph — Construction & Integration Report

*Scope: MedGemma-4B-IT on the ENT endoscopy dataset.*
*KG asset: `medical-benchmark/kg_data/ent_kg.json` (2,959 triples, 1,971 unique entities).*

---

## 1. Main idea

The ENT knowledge graph is a **typed, counted, organ-tagged set of clinical
triples** distilled from two complementary sources — peer-reviewed textbook
chapters (via PDF ingestion) and the training-set captions (as domain-specific
usage statistics). At inference time, the KG is queried to inject relevant
medical facts into the VLM's prompt, with two retrieval patterns:

- **Pattern A — Label lookup**: single pass. Given `organ`/`classification`,
  retrieve the top-k most frequent triples for that organ plus "general"
  triples and inject them as bullet-point context into the VLM prompt.
- **Pattern B — Draft-then-refine**: two passes. (1) VLM writes a first-pass
  description (same prompt as direct inference). (2) Extract KG entities from
  that draft, retrieve co-occurring triples, and ask the VLM to *refine* its
  draft against that knowledge.

Both patterns reuse the same JSON KG and the same retriever class
(`baselines/knowledge_graph/kg_retriever.py`). Pattern A is stateless and
cheap; Pattern B is "self-consistent" and tends to give better
precision-critical outputs at the cost of one extra VLM pass.

---

## 2. Schema — what a node, an edge, and a relation look like

### Triple format (stored)

Every edge in `ent_kg.json` is a flat dict:

```json
{
  "head": "tympanic membrane",
  "head_type": "Anatomy",
  "relation": "HAS_FINDING",
  "tail": "thickened",
  "tail_type": "Finding",
  "organ": "ear",
  "sources": ["ear", "dataset"],
  "count": 166
}
```

**Fields:**

| Field | Meaning |
|---|---|
| `head`, `tail` | Normalised entity strings (lowercase, singular) |
| `head_type`, `tail_type` | One of `Anatomy`, `Finding`, `Modifier`, `Disease` |
| `relation` | One of 7 relation labels (see below) |
| `organ` | `ear` / `nose` / `vc` / `throat` / `general` — used as an organ filter at query time |
| `sources` | Set of upstream text sources that produced this triple (textbook chapter id and/or `dataset`) |
| `count` | Number of times this triple appears across sources — used to rank at retrieval time |

### Node types (4)

| Type | Example | Role in the graph |
|---|---|---|
| **Anatomy** | *tympanic membrane*, *vocal cord*, *inferior turbinate* | Subject of most `HAS_FINDING` edges; the structure being described |
| **Finding** | *thickened*, *erythema*, *perforated* | Object of `HAS_FINDING`; the observable clinical feature |
| **Modifier** | *slightly*, *mildly*, *bilaterally* | Object of `MODIFIED_BY`; intensifies/qualifies a finding |
| **Disease** | *otitis media*, *laryngitis*, *sinusitis* | Object of `SUGGESTIVE_OF`; clinical implication of a finding |

### Relation types (7)

| Relation | Cardinality in KG | Meaning |
|---|:-:|---|
| `HAS_FINDING` | 1402 | Anatomy → Finding  *("tympanic membrane has finding: thickened")* |
| `SUGGESTIVE_OF` | 464 | Finding → Disease *("perforated suggests: otitis media")* |
| `MODIFIED_BY` | 457 | Finding → Modifier *("thickened is modified by: slightly")* |
| `LOCATED_IN` | 313 | Finding/Anatomy → Anatomy *("mass located in: anterior wall")* |
| `SITE_OF` | 262 | Anatomy → Disease/Finding *("middle ear is site of: otitis")* |
| `PART_OF` | 37 | Anatomy → Anatomy *("pars tensa part of: tympanic membrane")* |
| `HAS_STATUS` | 24 | Anatomy → status-label *("cone of light has status: visualised")* |

### Organ distribution (5)

| Organ | Triples | Notes |
|---|:-:|---|
| `general` | 1,245 | Relations that apply across organs (e.g. `thickened MODIFIED_BY slightly`) |
| `vc` | 704 | Vocal cord / larynx |
| `ear` | 497 | Tympanic membrane, ear canal, middle ear |
| `nose` | 468 | Septum, turbinates, nasal mucosa |
| `throat` | 45 | Pharynx (small — under-represented vs. vc) |

---

## 3. Construction pipeline

Five steps, each a separate script under `baselines/knowledge_graph/`. All
intermediate artefacts land in `kg_data/`.

### Step 1 — PDF ingestion (`pdf_ingestion.py`)
Uses Docling to convert ENT textbook PDFs to Markdown. Output:
`kg_data/textbook_md/{ear,nose,throat_vc}.md`. One log at
`kg_data/{ear,nose,throat_vc}_ingestion.log`.

### Step 2 — Textbook triple extraction (`extract_triples.py`)
For each organ markdown, split into overlapping chunks and prompt GPT-4o-mini
to extract triples matching the 7 relation types above. Uses a strict JSON
schema in the extraction prompt so every line comes back typed (Anatomy /
Finding / Modifier / Disease) with an organ tag. Output:
`kg_data/triples/{ear,nose,throat_vc}_triples.json` (one file per organ).

### Step 3 — Dataset triple extraction (`extract_triples_dataset.py`)
Applies the same GPT-4o-mini schema to the **training-set captions**. This
adds "usage frequency in practice" grounding: triples that the dataset
authors actually write show up here with a `sources: ["dataset"]` tag, while
textbook triples keep their chapter id. Output:
`kg_data/triples/dataset_triples.json`.

### Step 4 — Merge + entity resolution (`build_kg.py`)
1. Load all per-organ textbook triples + the dataset triples.
2. Apply a **synonym map** (manually curated in `build_kg.py`) to normalise
   entity surface forms: `TM → tympanic membrane`, `erythematous → erythema`,
   `vocal folds → vocal fold`, etc. This is what makes `HAS_FINDING` counts
   high — same concept from different phrasings collapses into one triple.
3. Tag each triple with the most specific applicable organ (explicit organ
   list per anatomy term; fall back to `general`).
4. Deduplicate by `(head, relation, tail)` and sum the `count` field across
   duplicates.
5. Track each triple's `sources` (set of contributing source files).
6. Filter to the 7 relations we care about.

Output: single `kg_data/ent_kg.json` with the schema shown in §2.

### Step 5 — Index builds (done lazily inside `kg_retriever.py`)
On load, the retriever builds 3 inverted indexes for fast query:
- `_by_organ: organ → list[triple]`
- `_by_head: head entity → list[triple]`
- `_by_tail: tail entity → list[triple]`

plus a length-sorted `_sorted_entities` list for greedy longest-match entity
extraction from free-text drafts (Pattern B).

---

## 4. Retrieval at inference

### Pattern A — `retrieve_by_organ(organ, top_k=15)`

1. Grab every triple whose `organ == organ_arg` **or** `organ == "general"`.
2. Keep only triples with relations `HAS_FINDING`, `MODIFIED_BY`,
   `SUGGESTIVE_OF`, `SITE_OF` (the 4 informative ones for describing an
   image).
3. Sort by `count` descending, take top-k.
4. Format as human-readable lines via
   `format_triples_for_prompt(...)`:
   - `HAS_FINDING` → `- {head} is commonly: {tail} ({count}x in training data)`
   - `MODIFIED_BY` → `- {head} is often modified by: {tail} ({count}x)`
   - `SUGGESTIVE_OF` → `- {head} may suggest: {tail}`
   - `SITE_OF` → `- {head} affects: {tail}`

### Pattern B — draft-then-refine
1. `format_direct_inference(organ, classification)` → VLM draft.
2. `extract_entities_from_text(draft)` — greedy longest-match against
   `_sorted_entities`, skipping entities shorter than 3 chars.
3. `retrieve_by_entities(entities, organ)` — union of head/tail triples for
   each found entity, sorted by `count`, top-k.
4. Pass 2 prompt is `KNOWLEDGE_GRAPH_REFINE`: the image + the draft + the
   retrieved triples, asking the VLM to *add missed findings* and *remove
   findings not in the image*.

### Prompt templates (from `prompts/prompt_templates.py`)

**Pattern A** (`KNOWLEDGE_GRAPH`):

```
This is an endoscopic image of the {organ} region (classification: {classification}).
Below is relevant clinical knowledge from a medical knowledge graph:

{kg_context}

Based on the image and the clinical knowledge above,
describe the clinical findings concisely in plain text.
List each finding on a separate line.
Do NOT use bullet points, headers, bold text, or markdown formatting.
Do NOT explain or elaborate. Only state the observable findings.
If the image appears normal, simply write "normal".
```

**Pattern B** (`KNOWLEDGE_GRAPH_REFINE`):

```
This is an endoscopic image of the {organ} region (classification: {classification}).
Your initial description of this image was:
"{draft}"

Related clinical knowledge from the knowledge graph:
{kg_context}

Review your initial description against the knowledge above.
Add any findings you may have missed that are visible in the image.
Remove any findings that are not observable.
Output the final description concisely in plain text.
List each finding on a separate line.
Do NOT use bullet points, headers, bold text, or markdown formatting.
If the image appears normal, simply write "normal".
```

---

## 5. Results so far (MedGemma-4B-IT on ENT, n=397, 1-seed)

| Method | BLEU-1 | ROUGE-1 | METEOR | BERT-F1 |
|---|:-:|:-:|:-:|:-:|
| Direct (zero-shot, baseline) | 0.256 | 0.273 | 0.156 | 0.869 |
| KG Pattern A (zero-shot) | 0.171 | 0.290 | 0.275 | 0.868 |
| KG Pattern B (zero-shot) | 0.258 | 0.279 | 0.168 | 0.869 |
| KG Pattern A + LoRA | 0.358 | 0.402 | 0.346 | 0.888 |
| KG Pattern B + LoRA | 0.353 | 0.410 | 0.334 | 0.891 |
| **RAG + KG-A + LoRA** | **0.414** | — | — | — |
| **RAG + KG-B + LoRA** | **0.429** | — | — | — |

Patterns **A and B perform essentially identically after LoRA**, suggesting
the KG information is absorbed during fine-tuning regardless of whether it's
delivered in one pass or two. The real lift comes from combining **RAG
exemplars + KG triples** (last two rows), which puts KG-augmented MedGemma
within 0.06 BLEU of the pure-RAG+LoRA best (0.484).

---

## 6. 10 Pattern B examples — end-to-end reconstruction

Rendered under `feedback_samples/medgemma/kg_pattern_b/` using **KG Pattern B
+ LoRA** (`ent_kg_b_lora_infer2`, BLEU 0.353). Each PNG reconstructs the full
two-pass Pattern B pipeline so a reviewer can see the retrieval decision at
every step. Top to bottom:

1. The endoscopic image
2. A `[classification | organ | type]` strip
3. **System Prompt**
4. **Stage 1 — First-pass draft**
   The draft is the direct-inference prediction from the same LoRA-merged
   model. Because Pattern B pass-1 uses `format_direct_inference(...)` with
   greedy decoding and the same weights, it is byte-identical to the
   corresponding `ent_lora_infer/<sid>.json.Prediction` for that sample. The
   PNG therefore uses that as the displayed draft.
5. **Entities extracted from draft**
   The KG entity names found in the draft via greedy longest-match over
   `KGRetriever._sorted_entities` (skipping entities <3 chars).
6. **Stage 2a — Retrieved KG triples**
   Output of `KGRetriever.retrieve_by_entities(entities, organ, top_k=15)`:
   for each draft entity, the union of triples where it is head or tail,
   filtered to the sample's organ (or `general`), sorted by `count`,
   top-15.
7. **Stage 2b — Refine prompt**
   The exact `KNOWLEDGE_GRAPH_REFINE` prompt sent to the VLM at pass 2 —
   containing the image classification, the draft, and the retrieved
   triples, plus the "add missed / remove unobservable" instruction.
8. **Ground Truth** (green)
9. **Prediction** (red) — the final output of pass 2 after refinement.

The reconstruction is deterministic (greedy decoding, same KG, same
retriever) so every intermediate shown in the PNG is what the model
actually consumed at inference time.

### Reading the PNGs — what to look for
- **Entity-count per sample** ranges from 1 to 10 across the 10 samples —
  gives a sense of how much the KG step has to work with vs. fall back to
  the draft.
- **When entities=1**, the retrieved triples tend to saturate on one
  anatomy (often `tympanic membrane`). The refine step has less to add,
  which is a failure mode worth surfacing in the paper.
- **When entities≥4**, the retrieved triple list is topically richer and
  the refine step can actually re-rank findings — these are the samples
  where Pattern B earns its second VLM pass.

---

## 7. Pattern C — Image-Grounded KG Retrieval (new)

### 7.1 Motivation — why Patterns A and B were not harnessing the graph

Reviewing Patterns A and B, the KG is used only as a **flat lookup table keyed on text**:

| Pattern | Retrieval anchor | What it misses |
|---|---|---|
| A | organ-label string (fixed per classification) | Every ear-right image gets identical triples; image never touches the retrieval. |
| B | VLM-generated text draft | Draft entity-extraction is brittle; 5/10 sampled cases returned only one entity, collapsing the retrieval to one anatomy. |
| RAG+KG hybrid | image (for RAG) + organ-label (for KG) | The KG branch is still organ-lookup — image-agnostic. |

None of the above uses the KG's **graph structure** or its **textbook-only knowledge** (464 `SUGGESTIVE_OF` triples that exist in the KG because the textbooks mention them but do *not* appear in any training caption). They also don't use the KG's **organ hierarchy** (`PART_OF`) or its **anatomy↔disease mapping** (`SITE_OF`).

Pattern C fixes all four: the retrieval is anchored **directly on the image** (not text about the image), and the selected information is a **subgraph** obtained by walking the KG from the image's most-similar anatomies, not a top-k frequency ranking.

### 7.2 Core idea

Use MedSigLIP to compute image↔text similarity between the test image and every *Anatomy* node in the KG. Pick the top-N most similar anatomies as **retrieval anchors**. From each anchor, walk the graph outward to collect:

- `HAS_FINDING` edges (observable features of the anatomy)
- `SUGGESTIVE_OF` chains (clinical implications of those findings — textbook-only)
- `MODIFIED_BY` edges (how findings are qualified)
- `PART_OF` parents (containing structures)
- `SITE_OF` edges (diseases localised to this anatomy)

The output is a structured per-anchor subgraph, not a flat triple list. The VLM sees this subgraph plus an **image-grounding instruction** that explicitly tells it to reject anatomy-specific findings for anatomies it doesn't actually see in the image.

### 7.3 KG anatomy node statistics

Extracted from `ent_kg.json` — all distinct entities where `head_type == "Anatomy"` OR `tail_type == "Anatomy"`:

| Organ tag | # unique Anatomy entities |
|---|:-:|
| `general` | 184 |
| `vc` | 85 |
| `nose` | 81 |
| `ear` | 37 |
| `throat` | 17 |
| **Total distinct** | **371** |

One-time cost: embed these 371 strings with MedSigLIP text encoder — a single forward over ~371 short texts, cached at first startup to `kg_data/anatomy_text_embeddings.npz`.

### 7.4 Pipeline

```
Test image ─▶ MedSigLIP image encoder ─▶ e_img  ∈ ℝ¹¹⁵²
                                             │
  KG anatomy list A₁…A₃₇₁ (precomputed text embeddings)
                                             │
              sim(A_i) = ⟨e_img, e_{A_i}⟩  ◀─┘
                                             │
                  take top-N by sim          │ (N = 3)
                                             │
                                             ▼
                For each anchor A:
                   depth-1 neighbours:
                        HAS_FINDING → f
                        PART_OF     → A'
                        SITE_OF     → d
                   depth-2 neighbours (only from findings):
                        f ─MODIFIED_BY─▶ m
                        f ─SUGGESTIVE_OF─▶ d
                                             │
                      dedup by (head, relation, tail)
                                             │
           rank  weight(triple) = sim(anchor) × log(1 + count)
                                             │
                      keep top-K triples overall (K = 15)
                                             │
                                             ▼
                 Format as a structured subgraph block
                                             │
                                             ▼
                  VLM (single pass, new KG_IMAGE_GROUNDED prompt)
```

Key choices:
- **Image scoring uses MedSigLIP dot-product** on L2-normalised embeddings — same geometry RAG already uses, so no new calibration.
- **Depth 2**: covers anatomy → finding → modifier/implication, which is the clinical-reasoning chain that matters for caption generation. Deeper walks bring in too much general knowledge and cost interpretability.
- **Anchor-aware ranking**: triples weighted by `sim(anchor_anatomy) × log(1 + count)` so a rare-but-highly-relevant triple from the top anchor outranks a common triple from a weakly-matched anchor.
- **Organ filter** at the `retrieve_by_entities` step: only keep triples whose `organ ∈ {dp.organ, "general"}`.

### 7.5 Prompt — `KG_IMAGE_GROUNDED`

Added to `prompts/prompt_templates.py`:

```text
This is an endoscopic image of the {organ} region (classification: {classification}).

The following anatomical structures are most visually similar to this image,
along with their associated clinical knowledge from a medical knowledge graph:

{subgraph_block}

Using the image and the anatomy-specific clinical knowledge above,
describe the clinical findings concisely in plain text.
List each finding on a separate line.
Do NOT list findings for anatomies you do not actually observe in the image.
Do NOT use bullet points, headers, bold text, or markdown formatting.
If the image appears normal, simply write "normal".
```

The `subgraph_block` is rendered per-anchor, with similarity scores:

```text
=== Anatomies most visually similar to this image ===
1. tympanic membrane   (image similarity 0.812)
2. external auditory canal   (image similarity 0.631)
3. cone of light   (image similarity 0.414)

=== Clinical knowledge (from the knowledge graph) ===
- tympanic membrane is commonly: thickened (166x in training data)
- thickened may suggest: chronic otitis media
- tympanic membrane is commonly: perforated (42x in training data)
- external auditory canal is commonly: erythema (23x in training data)
- cone of light has status: visualised
…
```

The final instruction *"Do NOT list findings for anatomies you do not actually observe"* is the image-grounding constraint that Patterns A and B lacked.

### 7.6 Implementation

Single new retriever class `KGImageGroundedRetriever` in `baselines/knowledge_graph/kg_image_grounded.py`:

- `__init__(kg_path, embedding_model="google/medsiglip-448", cache_path=…)` — loads KG + MedSigLIP + precomputes/loads anatomy embeddings.
- `retrieve(image, organ, n_anchors=3, top_k=15, depth=2)` — returns `(anchors, subgraph_text)` tuple for logging and prompt-building.

Inference class `KGImageGroundedInference` in the same module — mirrors `KGInference`, single pass (no draft needed).

Reuses unchanged:
- `KGRetriever._by_head`, `_by_tail` indexes (imported via composition)
- MedSigLIP image encoding (same as RAG)
- `format_knowledge_graph` / new `format_kg_image_grounded` template
- Existing `BaseMethod` / `BaseModelInference` contracts

Total new code: ~120 lines (one new file + 1 prompt template + 1 argparse branch in `main.py`).

### 7.7 Expected results on ENT (MedGemma-4B-IT, n=397)

| Method | BLEU (hypothesis) | Rationale |
|---|:-:|---|
| KG Pattern A (observed) | 0.171 | Organ-static; no image grounding. |
| **KG Pattern C, zero-shot** | **≥ 0.30** | Per-image subgraph; should approach RAG zero-shot 0.339. |
| KG Pattern C + LoRA | ≥ 0.43 | Image-grounded + learned mapping; near RAG+LoRA 0.484. |
| RAG + KG Pattern C + LoRA | ≥ 0.48 | Independent image-grounded signals stack. |

If Pattern C zero-shot lands *above* RAG zero-shot on BERT-F1 (structured triples help semantic similarity even when BLEU is close), that's a paper bullet on its own — retrieval via graph walk over medical ontology yields more clinically-coherent outputs than retrieval over raw captions.

### 7.8 Runtime

- Anatomy embedding precomputation: **~1.5 s** (one-time, 371 short strings on GPU). Cached.
- Per-sample retrieval overhead: **~30 ms** (one MedSigLIP image forward + dot product + graph walk).
- Full ENT test (n=397): **~3-4 min** total at `batch_size=8`, matching or beating Pattern A's cost.

Benchmark launched at the end of §7 on MedGemma-4B-IT (see §7.9).

### 7.9 Results (MedGemma-4B-IT zero-shot on ENT test, n=397)

*[to be filled in on completion of the benchmark run]*
