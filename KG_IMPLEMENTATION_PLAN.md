# Knowledge Graph Baseline - Implementation Plan

## 1. Overview

Build a Knowledge Graph (KG) from ENT textbooks + dataset descriptions, then use it to provide structured clinical knowledge as context for the VLM during inference. The KG captures relationships between anatomical structures, clinical findings, modifiers, regions, and diseases that flat text retrieval cannot represent.

**Goal**: At inference time, given an endoscopic image with its classification (e.g., `ear-left`, `nose-right`), query the KG for relevant anatomy-finding-disease triples and inject them into the VLM prompt alongside the image.

**Data sources**:
- 4 ENT textbooks (PDFs in `book_ent/`): provide Disease and SUGGESTIVE_OF edges (clinical knowledge not present in image descriptions)
- 2,017 training descriptions (in `dataset/`): provide Anatomy-Finding-Modifier instance data from real endoscopic observations

---

## 2. KG Schema

### Node Types (6)

| Node Type | Description | Examples from Dataset |
|-----------|-------------|---------------------|
| **Anatomy** | Named anatomical structure | tympanic membrane, nasal mucosa, vocal cord, epiglottis, turbinate, cone of light, arytenoid cartilages, external auditory canal |
| **Finding** | Observable clinical state | intact, thickened, erythematous, edematous, perforated, retracted, congested, ulcerated, pale |
| **Modifier** | Degree, extent, or qualifier | slightly, severely, bilaterally, diffusely, partially |
| **Region** | Sub-location or laterality | posterior quadrant, anterior third, left, right, bilateral, inferior quadrant |
| **Disease** | Named clinical condition | otitis media, nasal polyp, vocal cord nodule, cholesteatoma, deviated septum, chronic tonsillitis |
| **Normality** | Binary status node | normal, abnormal |

### Edge Types (7)

| Edge | Source -> Target | Example |
|------|-----------------|---------|
| `HAS_FINDING` | Anatomy -> Finding | (tympanic membrane) -[HAS_FINDING]-> (thickened) |
| `MODIFIED_BY` | Finding -> Modifier | (thickened) -[MODIFIED_BY]-> (slightly) |
| `LOCATED_IN` | Finding -> Region | (erythema) -[LOCATED_IN]-> (posterior quadrant) |
| `PART_OF` | Anatomy -> Anatomy | (cone of light) -[PART_OF]-> (tympanic membrane) |
| `SUGGESTIVE_OF` | Finding -> Disease | (pearly white mass) -[SUGGESTIVE_OF]-> (cholesteatoma) |
| `SITE_OF` | Disease -> Anatomy | (otitis media) -[SITE_OF]-> (middle ear) |
| `HAS_STATUS` | Anatomy -> Normality | (tympanic membrane) -[HAS_STATUS]-> (normal) |

### Concrete Example

Description: *"the tympanic membrane is intact but slightly thickened, the cone of light is visualized"*

```
(tympanic_membrane:Anatomy) -[HAS_FINDING]-> (intact:Finding)
(tympanic_membrane:Anatomy) -[HAS_FINDING]-> (thickened:Finding)
(thickened:Finding)           -[MODIFIED_BY]-> (slightly:Modifier)
(cone_of_light:Anatomy)      -[PART_OF]->     (tympanic_membrane:Anatomy)
(cone_of_light:Anatomy)      -[HAS_FINDING]-> (visualized:Finding)
(tympanic_membrane:Anatomy)  -[HAS_STATUS]->  (abnormal:Normality)
```

---

## 3. Implementation Steps

### Step 1: PDF Ingestion (Textbooks -> Markdown)

**What**: Convert 4 ENT textbook PDFs into clean markdown text for downstream extraction.

**Tool**: [Docling](https://github.com/docling-project/docling) (`pip install docling`)
- Runs locally on CPU, no API keys needed
- 97.9% accuracy on complex medical tables
- Outputs clean markdown preserving structure, tables, and figure captions

**Input**: 4 PDFs from `book_ent/`:
1. `An Atlas of Diagnostic Nasal Endoscopy` (9.8 MB) - nasal anatomy, findings
2. `Atlas of Laryngoscopy` (132 MB) - throat/vc anatomy, vocal cord pathology
3. `Color Atlas of ENT Diagnosis` (34 MB) - comprehensive ENT coverage
4. `Color Atlas of Endo-otoscopy` (68 MB) - ear anatomy, tympanic membrane pathology

**Output**: 4 markdown files in `kg_data/textbook_md/`

**Process**:
- Convert each PDF to markdown using Docling
- Review output quality, especially tables and figure captions (these contain disease-anatomy-finding relationships)
- Optionally chunk the markdown into sections by chapter/heading for more granular processing

### Step 2: Triple Extraction from Textbooks

**What**: Extract (entity, relation, entity) triples from textbook markdown using an LLM, following the ENT KG schema.

**Tool**: Neo4j `SimpleKGPipeline` from `neo4j-graphrag` package
- Accepts text (or PDF directly with `from_pdf=True`)
- Uses an LLM (GPT-4o-mini, Claude, Gemini, or local Ollama) to extract entities and relations
- Supports custom schema enforcement via `entities`, `relations`, and `potential_schema` parameters
- Performs automatic entity resolution (deduplication)

**Configuration**:
```python
entities = ["Anatomy", "Finding", "Modifier", "Region", "Disease"]
relations = ["HAS_FINDING", "MODIFIED_BY", "LOCATED_IN", "PART_OF", "SUGGESTIVE_OF", "SITE_OF"]
potential_schema = [
    ("Anatomy", "HAS_FINDING", "Finding"),
    ("Finding", "MODIFIED_BY", "Modifier"),
    ("Finding", "LOCATED_IN", "Region"),
    ("Finding", "SUGGESTIVE_OF", "Disease"),
    ("Disease", "SITE_OF", "Anatomy"),
    ("Anatomy", "PART_OF", "Anatomy"),
]
```

**Output**: Triples stored in Neo4j graph database. The textbooks primarily contribute:
- `SUGGESTIVE_OF` edges (which findings suggest which diseases)
- `SITE_OF` edges (which diseases affect which anatomy)
- Additional Anatomy `PART_OF` relationships

### Step 3: Triple Extraction from Dataset Descriptions

**What**: Extract triples from the 2,017 training image descriptions (English). These provide the Anatomy-Finding-Modifier core with real clinical instance data.

**Option A - LLM-based extraction** (same `SimpleKGPipeline`):
- Process each description through the same schema-enforced pipeline
- Advantage: consistent with textbook extraction, handles complex sentences
- Cost: requires LLM API calls for ~2,017 descriptions

**Option B - NER + rule-based extraction** (scispaCy + custom rules):
- Use `scispaCy` (`en_ner_bionlp13cg_md` model) for biomedical NER to extract anatomy and finding entities
- Use `MedCAT` for UMLS/SNOMED-CT concept linking (entity normalization)
- Apply rule-based relation extraction based on sentence structure:
  - Subject anatomy + predicate finding = `HAS_FINDING`
  - Finding + degree adverb = `MODIFIED_BY`
  - Finding + location PP = `LOCATED_IN`
- Advantage: no LLM API cost, faster, deterministic
- Disadvantage: requires more initial rule engineering

**Recommended**: Use Option A (LLM extraction) for consistency and quality. The dataset has only ~2,017 descriptions (manageable API cost). Then optionally validate with scispaCy NER.

**Output**: Instance-level triples added to the same Neo4j graph. Each triple is linked to the source image's organ and classification for later querying.

### Step 4: Entity Resolution and Graph Cleanup

**What**: Merge duplicate entities that refer to the same concept but have different surface forms.

**Examples**:
- "TM" = "tympanic membrane"
- "erythematous" = "erythema"
- "edematous" = "edema"
- "arytenoids" = "arytenoid cartilages"

**Approach**:
- `SimpleKGPipeline` with `perform_entity_resolution=True` handles basic deduplication automatically
- Additionally, build a manual synonym map for ENT-specific abbreviations
- Optionally use MedCAT SNOMED-CT linking to normalize entities to standard medical concept IDs

**Output**: Clean deduplicated graph. Expected size: ~200-500 unique entities, ~1,000-3,000 triples.

### Step 5: KG Storage

**What**: Store the final graph for efficient querying at inference time.

**Option A - Neo4j** (recommended by blueprint):
- Neo4j Community Edition (free, local) or AuraDB free tier (cloud)
- Native Cypher query language for graph traversal
- Built-in vector search (v5.11+) for hybrid retrieval
- `VectorCypherRetriever` combines embedding similarity with graph traversal
- Best for: complex multi-hop queries, visualization, iterative development

**Option B - JSON file** (simpler, no external dependency):
- Export triples as JSON: `[{"head": ..., "relation": ..., "tail": ..., "head_type": ..., "tail_type": ...}, ...]`
- Load into Python dict/networkx at inference time
- Query with simple Python functions (filter by organ, anatomy, finding)
- Best for: quick prototyping, portable, no database setup

**Recommended**: Start with Option B (JSON export) for the benchmark codebase to keep it self-contained. Provide Option A as an advanced configuration for users who want Neo4j.

### Step 6: KG Retrieval at Inference Time

**What**: Given a test image's metadata (organ, classification, normal/abnormal), retrieve relevant KG triples to inject into the VLM prompt.

**Retrieval Pattern A - Classification label lookup** (simplest, start here):
- Use the image's existing classification (`ear-left`, `nose-right`, etc.) and normality status as entry points
- Query: find all triples where Anatomy belongs to the given organ region
- Example for `ear-left, abnormal`:
  ```
  All Anatomy nodes related to "ear" ->
    their HAS_FINDING edges ->
      any MODIFIED_BY / LOCATED_IN edges ->
        any SUGGESTIVE_OF Disease edges
  ```
- Filter to only abnormal-associated triples if classification is abnormal
- Return top-N most relevant triples (ranked by frequency in training data or graph centrality)

**Retrieval Pattern B - Draft-then-refine** (more sophisticated):
1. Generate a draft caption using the VLM (direct inference, no KG)
2. Run NER on the draft to extract anatomy/finding entities
3. Query the KG for those specific entities to get related triples (co-occurring findings, diseases, typical modifiers)
4. Construct enriched prompt with draft + KG triples
5. Generate refined caption
- Requires scispaCy for NER, two VLM passes per image
- Expected: better precision because queries are based on what the VLM actually sees

**Recommended**: Implement Pattern A first. It's simple, fast (single VLM pass), and directly comparable to the existing baselines. Pattern B can be added as a `--kg_mode` flag later.

### Step 7: Prompt Design

**What**: Design the prompt template that combines the image, classification, and KG triples.

**Template**:
```
This is an endoscopic image of the {organ} region (classification: {classification}).

Relevant clinical knowledge from the knowledge graph:
{kg_triples}

Based on the image and the clinical knowledge above,
describe the clinical findings concisely in plain text.
List each finding on a separate line.
Do NOT use bullet points, headers, bold text, or markdown formatting.
Do NOT explain or elaborate. Only state the observable findings.
If the image appears normal, simply write "normal".
```

**KG triples formatting** (in the prompt):
```
- tympanic membrane HAS_FINDING thickened (MODIFIED_BY slightly)
- tympanic membrane HAS_FINDING perforated (LOCATED_IN inferior quadrant)
- perforated tympanic membrane SUGGESTIVE_OF chronic otitis media
- cone of light PART_OF tympanic membrane
```

**Key design decisions**:
- Keep the same output format instructions as Direct Inference and LoRA baselines (plain text, one finding per line)
- KG triples are presented as structured facts, not natural language paragraphs
- Limit to top-N triples (e.g., 10-15) to avoid prompt length issues

### Step 8: Integration into Benchmark Codebase

**What**: Implement the KG baseline within the existing modular structure.

**Files to implement**:

1. **`baselines/knowledge_graph/kg_builder.py`** - CLI script
   - Load textbook markdowns and dataset descriptions
   - Extract triples using LLM (or scispaCy)
   - Perform entity resolution
   - Save KG as JSON file (and optionally to Neo4j)
   - CLI: `python -m baselines.knowledge_graph.kg_builder --dataset_dir ... --textbook_dir ... --output_path ./ent_kg.json`

2. **`baselines/knowledge_graph/kg_retriever.py`** - KG query module
   - Load KG from JSON (or connect to Neo4j)
   - Implement `retrieve(organ, classification, abnormality_type, top_k)` -> list of formatted triples
   - Support Pattern A (label lookup) and optionally Pattern B (draft-refine)

3. **`baselines/knowledge_graph/method.py`** - KGInference class
   - Extends `BaseMethod`
   - Takes a model wrapper (MedGemma base or LoRA fine-tuned) + KG retriever
   - Builds prompt with KG triples, calls model
   - Supports batch inference

4. **`prompts/prompt_templates.py`** - Update `KNOWLEDGE_GRAPH` template
   - Add `classification` parameter
   - Use same output format instructions as other baselines

5. **`main.py`** - Wire up `--method kg`
   - Add `--kg_path` argument (path to KG JSON)
   - Build KGRetriever, pass to KGInference

**Usage flow**:
```bash
# Step 1: Build KG (one-time)
python -m baselines.knowledge_graph.kg_builder \
    --dataset_dir ../dataset \
    --split_dir ../splitted_data_id \
    --textbook_dir ../book_ent \
    --output_path ../ent_kg.json

# Step 2: Run inference
python main.py \
    --method kg \
    --model_path google/medgemma-4b-it \
    --kg_path ../ent_kg.json \
    --dataset_dir ../dataset \
    --image_dir ../ent_images \
    --split_dir ../splitted_data_id \
    --output_dir ../ent_kg_infer \
    --batch_size 4
```

### Step 9: KG + LoRA Fine-tuning (Optional, same pattern as RAG+LoRA)

**What**: Train LoRA with KG triples in the prompt, so the fine-tuned model learns to use structured knowledge.

- Add `--use_kg` flag to `baselines/finetune_lora/train.py`
- During training data preparation, for each sample, retrieve relevant KG triples and include them in the prompt
- Same pattern as `--use_rag` but with KG context instead of retrieved descriptions
- At inference: use `--method kg --adapter_path ../lora_medgemma_kg`

### Step 10: KG + RAG Combined (Optional)

**What**: Combine both RAG (similar image descriptions) and KG (structured medical knowledge) in a single prompt.

**Prompt structure**:
```
[Image metadata: organ, classification]
[KG triples: structured anatomy-finding-disease relationships]
[RAG descriptions: descriptions from similar images]
[Instruction: describe the findings]
```

This follows the MedGraphRAG pattern: textbooks as ontology (KG), dataset as instances (RAG).

---

## 4. Dependencies

| Tool | Purpose | Install |
|------|---------|---------|
| `docling` | PDF to markdown conversion | `pip install docling` |
| `neo4j-graphrag` | Triple extraction + KG pipeline | `pip install neo4j-graphrag` |
| `neo4j` | Graph database (optional) | Community Edition or AuraDB free tier |
| `scispacy` | Biomedical NER (optional, for validation) | `pip install scispacy` + model download |
| `medcat` | SNOMED-CT entity linking (optional) | `pip install medcat` |
| LLM API | For triple extraction (GPT-4o-mini or Claude) | API key required |

---

## 5. Expected Outcomes

- **Graph size**: ~200-500 unique entities, ~1,000-3,000 triples
- **KG provides** what flat RAG cannot: structured anatomy-finding-disease relationships, typical co-occurrences, and differential diagnosis information from textbooks
- **Expected improvement**: 10-15% over flat RAG (based on KG-LLaVA, KARGEN benchmarks)
- **Novel contribution**: No published KG work exists for ENT endoscopy specifically

---

## 6. Summary of Approach

```
[Textbook PDFs] --Docling--> [Markdown] --LLM/SimpleKGPipeline--> [KG Triples]
                                                                        |
[Dataset Descriptions] --------LLM/SimpleKGPipeline---------------->   |
                                                                        v
                                                                  [ENT Knowledge Graph]
                                                                        |
                                                               (query by organ/classification)
                                                                        |
                                                                        v
[Test Image + Classification] -----> [KG Triples for this organ] + [Image] --> [VLM] --> [Description]
```
