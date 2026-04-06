# ENT Benchmark

A benchmarking framework for evaluating Vision-Language Models (VLMs) on ENT (Ear, Nose, and Throat) endoscopic image description generation.

Given an endoscopic image, the model generates a clinical description of the findings. The generated descriptions are evaluated against ground truth annotations using BLEU, ROUGE, METEOR, and BERTScore.

## Dataset

The dataset contains endoscopic images across 4 organ categories:

| Organ   | Classifications         | Total Samples |
|---------|------------------------|---------------|
| Ear     | ear-left, ear-right    | 490           |
| Nose    | nose-left, nose-right  | 922           |
| Throat  | throat                 | 137           |
| VC      | vc-open, vc-closed     | 468           |

Each sample has:
- An endoscopic image (PNG)
- Classification label (organ + side/state)
- Type: `normal` or `abnormal`
- Ground truth description in Vietnamese and English

Data is pre-split into train/test sets via ID lists in `splitted_data_id/`.

## Baselines

| # | Method | Description | Status |
|---|--------|-------------|--------|
| 1 | **Direct Inference** | Feed image + prompt directly to a VLM, no training | Implemented |
| 2 | **LoRA Fine-tune** | Fine-tune VLM with QLoRA/LoRA on training set, then infer | Implemented |
| 3 | **RAG Retrieval** | Retrieve similar images (MedSigLIP + FAISS), use their descriptions as context | Implemented |
| 4 | **Knowledge Graph** | Build ENT KG from textbooks + dataset, use structured triples as context | Implemented |
| 5 | **RAG + KG Combined** | Combine similar image descriptions + KG triples in one prompt | Implemented |

## Project Structure

```
ent_benchmark/
├── main.py                          # Entry point (CLI)
├── requirements.txt                 # Dependencies with pinned versions
│
├── models/                          # Model wrappers (one per VLM backend)
│   ├── base_model.py                # BaseModelInference (abstract interface)
│   ├── base_trainer.py              # BaseModelTrainer (abstract interface for fine-tuning)
│   ├── medgemma.py                  # MedGemmaInference (google/medgemma-4b-it)
│   └── medgemma_trainer.py          # MedGemmaTrainer (QLoRA fine-tuning)
│
├── data_loader/
│   └── dataset.py                   # ENTDataset + DataPoint dataclass
│
├── prompts/
│   └── prompt_templates.py          # All prompt templates (one section per baseline)
│
├── baselines/
│   ├── base_method.py               # BaseMethod (abstract: inference, batch_inference)
│   ├── direct_inference/method.py   # DirectInference (fully implemented)
│   ├── finetune_lora/method.py      # FinetuneLoRA (fully implemented)
│   ├── finetune_lora/train.py       # LoRA training CLI entry point
│   ├── rag_retrieval/method.py      # RAGInference (fully implemented)
│   ├── rag_retrieval/retriever.py   # ImageRetriever - MedSigLIP + FAISS
│   ├── rag_retrieval/index_builder.py # Build FAISS index from training images
│   ├── knowledge_graph/method.py      # KGInference (Pattern A + Pattern B)
│   ├── knowledge_graph/kg_retriever.py # KG query module (organ lookup + entity-based)
│   ├── knowledge_graph/kg_builder.py  # Placeholder (see kg_data/ pipeline below)
│   ├── knowledge_graph/pdf_ingestion.py    # Step 1: PDF -> Markdown (Docling)
│   ├── knowledge_graph/extract_triples.py  # Step 2: Textbook -> triples (GPT-4o-mini)
│   ├── knowledge_graph/extract_triples_dataset.py # Step 3: Dataset -> triples
│   ├── knowledge_graph/build_kg.py    # Step 4-5: Merge, resolve, save KG JSON
│   ├── knowledge_graph/generate_drafts.py  # Generate drafts for Pattern B training
│   ├── rag_kg/method.py              # RAGKGInference (combined RAG + KG)
│
└── utils/
    ├── metrics.py                   # BLEU, ROUGE, METEOR, BERTScore (via HF evaluate)
    └── logger.py                    # Console logger setup
```

## Setup

```bash
conda create -n ent_bench python=3.11 -y
conda activate ent_bench
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## How to Run Inference

### Direct Inference (Baseline 1)

```bash
python main.py \
    --method direct \
    --model_path google/medgemma-4b-it \
    --dataset_dir ../dataset \
    --image_dir ../ent_images \
    --split_dir ../splitted_data_id \
    --output_dir ../ent_direct_infer \
    --output_csv ../ent_direct_infer/evaluation_direct.csv \
    --prompt_mode detailed \
    --batch_size 4
```

### LoRA Fine-tune (Baseline 2)

**Step 1: Train the LoRA adapter**

```bash
python baselines/finetune_lora/train.py \
    --model_path google/medgemma-4b-it \
    --dataset_dir ../dataset \
    --image_dir ../ent_images \
    --split_dir ../splitted_data_id \
    --output_dir ../lora_medgemma \
    --num_epochs 3 \
    --batch_size 4 \
    --learning_rate 2e-4 \
    --val_ratio 0.1
```

Training uses QLoRA (4-bit quantization + LoRA adapters) by default. The validation set is split from the training set (90/10), the test set is never used during training.

**Step 2: Run inference with the trained adapter**

```bash
python main.py \
    --method lora \
    --model_path google/medgemma-4b-it \
    --adapter_path ../lora_medgemma \
    --dataset_dir ../dataset \
    --image_dir ../ent_images \
    --split_dir ../splitted_data_id \
    --output_dir ../ent_lora_infer \
    --output_csv ../ent_lora_infer/evaluation_lora.csv \
    --batch_size 4
```

**Run training in tmux:**

```bash
tmux new-session -d -s ent_train 'source activate ent_bench && cd /path/to/medical-benchmark && python baselines/finetune_lora/train.py --model_path google/medgemma-4b-it --dataset_dir ../dataset --image_dir ../ent_images --split_dir ../splitted_data_id --output_dir ../lora_medgemma --num_epochs 3 --batch_size 4 2>&1 | tee train.log; exec bash'
tmux attach -t ent_train
```

**Run LoRA inference in tmux:**

```bash
tmux new-session -d -s ent_lora 'source activate ent_bench && cd /path/to/medical-benchmark && python main.py --method lora --model_path google/medgemma-4b-it --adapter_path ../lora_medgemma --dataset_dir ../dataset --image_dir ../ent_images --split_dir ../splitted_data_id --output_dir ../ent_lora_infer --output_csv ../ent_lora_infer/evaluation_lora.csv --batch_size 4 2>&1 | tee lora_infer.log; exec bash'
tmux attach -t ent_lora
```

#### Training CLI Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--model_path` | HuggingFace model ID | `google/medgemma-4b-it` |
| `--dataset_dir` | Path to annotation JSONs | Required |
| `--image_dir` | Path to image directory | Required |
| `--split_dir` | Path to train/test split ID directory | Required |
| `--output_dir` | Directory to save LoRA adapter | `./lora_adapter` |
| `--num_epochs` | Number of training epochs | 3 |
| `--batch_size` | Training batch size per device | 4 |
| `--gradient_accumulation_steps` | Gradient accumulation steps | 4 |
| `--learning_rate` | Learning rate | 2e-4 |
| `--val_ratio` | Fraction of train set used for validation | 0.1 |
| `--seed` | Random seed | 42 |

### RAG Retrieval (Baseline 3)

Uses MedSigLIP (`google/medsiglip-448`) to embed training images into a FAISS index. At inference time, retrieves the top-k most similar training images and inserts their descriptions as context into the prompt.

**Step 1: Build the FAISS index from training images**

```bash
python -m baselines.rag_retrieval.index_builder \
    --dataset_dir ../dataset \
    --image_dir ../ent_images \
    --split_dir ../splitted_data_id \
    --output_dir ../faiss_index \
    --batch_size 32
```

**Step 2: Run RAG inference**

```bash
python main.py \
    --method rag \
    --model_path google/medgemma-4b-it \
    --index_path ../faiss_index \
    --dataset_dir ../dataset \
    --image_dir ../ent_images \
    --split_dir ../splitted_data_id \
    --output_dir ../ent_rag_infer \
    --output_csv ../ent_rag_infer/evaluation_rag.csv \
    --batch_size 4 \
    --top_k 3
```

RAG also supports a fine-tuned model via `--adapter_path`:

```bash
python main.py \
    --method rag \
    --model_path google/medgemma-4b-it \
    --adapter_path ../lora_medgemma \
    --index_path ../faiss_index \
    --dataset_dir ../dataset \
    --image_dir ../ent_images \
    --split_dir ../splitted_data_id \
    --output_dir ../ent_rag_lora_infer \
    --output_csv ../ent_rag_lora_infer/evaluation_rag_lora.csv \
    --batch_size 4 \
    --top_k 3
```

**Run in tmux:**

```bash
# Build index
tmux new-session -d -s ent_index 'source activate ent_bench && python -m baselines.rag_retrieval.index_builder --dataset_dir ../dataset --image_dir ../ent_images --split_dir ../splitted_data_id --output_dir ../faiss_index 2>&1 | tee index_build.log; exec bash'

# RAG inference (after index is built)
tmux new-session -d -s ent_rag 'source activate ent_bench && cd /path/to/medical-benchmark && python main.py --method rag --model_path google/medgemma-4b-it --index_path ../faiss_index --dataset_dir ../dataset --image_dir ../ent_images --split_dir ../splitted_data_id --output_dir ../ent_rag_infer --output_csv ../ent_rag_infer/evaluation_rag.csv --batch_size 4 --top_k 3 2>&1 | tee rag_infer.log; exec bash'
```

#### RAG CLI Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--index_path` | Path to FAISS index directory (contains index.faiss + metadata.json) | Required |
| `--embedding_model` | Embedding model for retrieval | `google/medsiglip-448` |
| `--top_k` | Number of similar images to retrieve | 3 |
| `--adapter_path` | Optional LoRA adapter for the generation model | None |

### Knowledge Graph (Baseline 4)

Uses a medical knowledge graph built from ENT textbooks (via Docling + GPT-4o-mini extraction) and training set descriptions. The KG contains ~3,000 triples capturing anatomy-finding-disease relationships (e.g., `tympanic membrane -[HAS_FINDING]-> thickened`, `perforated -[SUGGESTIVE_OF]-> cholesteatoma`).

Two retrieval modes:

**Pattern A — Label Lookup** (single VLM pass):
- Query the KG by organ (ear/nose/throat/vc) to get all relevant triples for that region
- Inject top-k triples into the prompt as structured clinical knowledge
- Simple and fast, but can be noisy (many irrelevant triples for the specific image)

```
[Image] + [KG triples for this organ] + [instruction] --> VLM --> [description]
```

**Pattern B — Draft-then-Refine** (two VLM passes):
1. Pass 1: VLM generates a draft description from the image
2. Extract entities from the draft (e.g., "tympanic membrane", "thickened") using KG entity matching
3. Query KG for those specific entities to find co-occurring findings, typical modifiers, and clinical implications
4. Pass 2: VLM refines the draft using the targeted KG context (e.g., "thickened tympanic membrane commonly co-occurs with cone of light not visualized")

```
[Image] --> VLM Pass 1 --> [draft] --> extract entities --> KG query
    --> [Image] + [draft] + [targeted KG triples] --> VLM Pass 2 --> [refined description]
```

Pattern B is more precise (queries based on what the model actually detected) but costs 2x inference time.

**Step 1: Build the KG (one-time pipeline)**

```bash
# 1a. Convert textbook PDFs to markdown
python -m baselines.knowledge_graph.pdf_ingestion \
    --textbook_dir ../final_books \
    --output_dir ./kg_data/textbook_md

# 1b. Extract triples from textbooks (requires OPENAI_API_KEY in .env)
python -m baselines.knowledge_graph.extract_triples \
    --input_dir ./kg_data/textbook_md \
    --output_dir ./kg_data/triples

# 1c. Extract triples from training descriptions
python -m baselines.knowledge_graph.extract_triples_dataset \
    --dataset_dir ../dataset \
    --split_dir ../splitted_data_id \
    --output_dir ./kg_data/triples

# 1d. Merge and build final KG
python -m baselines.knowledge_graph.build_kg \
    --triples_dir ./kg_data/triples \
    --output_path ./kg_data/ent_kg.json
```

**Step 2: Run KG inference**

```bash
# Pattern A (label lookup, single pass)
python main.py \
    --method kg \
    --model_path google/medgemma-4b-it \
    --adapter_path ../lora_medgemma_kg \
    --kg_path ./kg_data/ent_kg.json \
    --kg_mode pattern_a \
    --kg_top_k 10 \
    --dataset_dir ../dataset \
    --image_dir ../ent_images \
    --split_dir ../splitted_data_id \
    --output_dir ../ent_kg_a_infer \
    --batch_size 4

# Pattern B (draft-then-refine, two passes)
python main.py \
    --method kg \
    --model_path google/medgemma-4b-it \
    --adapter_path ../lora_medgemma_kg_b \
    --kg_path ./kg_data/ent_kg.json \
    --kg_mode pattern_b \
    --kg_top_k 10 \
    --dataset_dir ../dataset \
    --image_dir ../ent_images \
    --split_dir ../splitted_data_id \
    --output_dir ../ent_kg_b_infer \
    --batch_size 1
```

**Fine-tune with KG prompt:**

```bash
# Pattern A
python -m baselines.finetune_lora.train \
    --use_kg --kg_path ./kg_data/ent_kg.json --kg_top_k 10 \
    --dataset_dir ../dataset --image_dir ../ent_images --split_dir ../splitted_data_id \
    --output_dir ../lora_medgemma_kg --num_epochs 3 --batch_size 4

# Pattern B (requires pre-generated drafts)
python -m baselines.knowledge_graph.generate_drafts \
    --model_path google/medgemma-4b-it \
    --dataset_dir ../dataset --image_dir ../ent_images --split_dir ../splitted_data_id \
    --output_path ./kg_data/train_drafts.json --batch_size 4

python -m baselines.finetune_lora.train \
    --use_kg_b --kg_path ./kg_data/ent_kg.json --drafts_path ./kg_data/train_drafts.json \
    --dataset_dir ../dataset --image_dir ../ent_images --split_dir ../splitted_data_id \
    --output_dir ../lora_medgemma_kg_b --num_epochs 3 --batch_size 4
```

### RAG + KG Combined (Baseline 5)

Combines both RAG (similar image descriptions) and KG (structured clinical triples) in a single prompt.

```bash
# Inference
python main.py \
    --method rag_kg \
    --model_path google/medgemma-4b-it \
    --adapter_path ../lora_medgemma_rag_kg \
    --index_path ../faiss_index \
    --kg_path ./kg_data/ent_kg.json \
    --top_k 3 --kg_top_k 10 \
    --dataset_dir ../dataset \
    --image_dir ../ent_images \
    --split_dir ../splitted_data_id \
    --output_dir ../ent_rag_kg_infer \
    --batch_size 4

# Fine-tune with combined RAG+KG prompt
python -m baselines.finetune_lora.train \
    --use_rag --index_path ../faiss_index --top_k 3 \
    --use_kg --kg_path ./kg_data/ent_kg.json --kg_top_k 10 \
    --dataset_dir ../dataset --image_dir ../ent_images --split_dir ../splitted_data_id \
    --output_dir ../lora_medgemma_rag_kg --num_epochs 3 --batch_size 4
```

### CLI Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--method` | Baseline to run: `direct`, `lora`, `rag`, `kg`, `rag_kg` | Required |
| `--model_path` | HuggingFace model ID or local path | Required |
| `--dataset_dir` | Path to annotation JSONs (ear-progress.json, etc.) | Required |
| `--image_dir` | Path to image directory | Required |
| `--split_dir` | Path to train/test split ID directory | Required |
| `--output_dir` | Directory to save per-sample result JSONs | None |
| `--output_csv` | Path to save per-sample metrics CSV | None |
| `--prompt_mode` | `detailed` (with classification/type) or `simple` | detailed |
| `--batch_size` | Batch size for parallel GPU inference | 1 |
| `--organ` | Filter by organ: `ear`, `nose`, `throat`, `vc` | None (all) |
| `--device` | Device for inference | cuda |
| `--max_new_tokens` | Max tokens to generate | 512 |

### Output

The `--output_dir` will contain:

- **Per-sample JSON** (one per image):
  ```json
  {
    "ImagePath": "path/to/image.png",
    "Classification": "ear-right",
    "Organ": "ear",
    "Type": "abnormal",
    "GroundTruth": "the tympanic membrane is intact...",
    "Prediction": "the tympanic membrane appears opaque..."
  }
  ```
- **evaluation_direct.csv** — per-sample metric scores
- **metrics_report.json** — aggregated BLEU, ROUGE, METEOR, BERTScore

### Run in Background (tmux)

```bash
tmux new-session -d -s ent_run 'conda activate ent_bench && python main.py --method direct --model_path google/medgemma-4b-it --dataset_dir ../dataset --image_dir ../ent_images --split_dir ../splitted_data_id --output_dir ../ent_direct_infer --batch_size 4 2>&1 | tee run.log; exec bash'

# Monitor
tmux attach -t ent_run
```

## Developer Guide

### Adding a New Model

To add a new VLM backend (e.g., Qwen-VL, LLaVA), create a new file in `models/`:

```python
# models/qwen_vl.py
import torch
from transformers import ...
from models.base_model import BaseModelInference

class QwenVLInference(BaseModelInference):

    def __init__(self, model_path: str, device: str = "cuda", ...):
        # Load your model and processor here
        ...

    def __call__(self, image, prompt, system_prompt=None) -> str:
        # Single image inference
        # Build messages, tokenize, generate, decode
        ...

    def batch_call(self, images, prompts, system_prompt=None) -> list[str]:
        # Batch inference
        ...
```

Then register it in `main.py > build_model()`:

```python
def build_model(args):
    if "medgemma" in args.model_path:
        return MedGemmaInference(...)
    elif "qwen" in args.model_path.lower():
        return QwenVLInference(...)
```

The key interface to implement is `BaseModelInference` (`models/base_model.py`):
- `__call__(image, prompt, system_prompt)` -> single string
- `batch_call(images, prompts, system_prompt)` -> list of strings

### Adding a New Baseline

Each baseline lives in its own directory under `baselines/`. To implement one:

**Step 1.** Create `baselines/your_method/method.py`:

```python
from baselines.base_method import BaseMethod
from data_loader.dataset import DataPoint

class YourMethod(BaseMethod):

    def __init__(self, model, ...):
        self.model = model
        # Load any additional resources (index, KG, adapter, etc.)

    def inference(self, data_point: DataPoint) -> str:
        image = data_point.load_image()
        prompt = ...  # Build your prompt
        return self.model(image, prompt)

    def batch_inference(self, data_points: list[DataPoint]) -> list[str]:
        # Optional: override for batch processing
        images = [dp.load_image() for dp in data_points]
        prompts = [self._build_prompt(dp) for dp in data_points]
        return self.model.batch_call(images, prompts)
```

**Step 2.** Add a prompt template in `prompts/prompt_templates.py`:

```python
YOUR_METHOD = (
    "Your prompt template with {placeholders}..."
)

@classmethod
def format_your_method(cls, **kwargs) -> str:
    return cls.YOUR_METHOD.format(**kwargs)
```

**Step 3.** Register in `main.py > build_method()`:

```python
elif args.method == "your_method":
    return YourMethod(model=model, ...)
```

And add to the `--method` choices in `parse_args()`.

**Step 4.** Add `__init__.py` exports:

```python
# baselines/your_method/__init__.py
from .method import YourMethod
```

### Key Design Decisions

- **Model and baseline are decoupled.** Any baseline can use any model wrapper. The model handles image+prompt->text; the baseline handles what prompt to build and what context to add.
- **`DataPoint`** is the universal data unit. It carries image path, metadata, and ground truth. Call `dp.load_image()` to get a PIL Image.
- **Results are saved immediately** after each batch, so partial results survive crashes.
- **Metrics** use the HuggingFace `evaluate` library (BLEU-1, ROUGE-1, METEOR, BERTScore-F1), consistent across all baselines.

## Results

Evaluation on the test set (397 samples) using MedGemma-4b-it. Metrics: BLEU-1, ROUGE-1, METEOR, BERTScore-F1.

| # | Method | BLEU-1 | ROUGE-1 | METEOR | BERTScore |
|---|--------|--------|---------|--------|-----------|
| 1 | Direct Inference (base) | 0.256 | 0.273 | 0.156 | 0.869 |
| 2 | LoRA Fine-tune | 0.418 | 0.465 | 0.361 | 0.902 |
| 3 | RAG top-3 (base) | 0.339 | 0.445 | 0.361 | 0.895 |
| 4 | RAG top-3 + LoRA (RAG-trained) | **0.484** | **0.526** | **0.402** | **0.913** |
| 5 | KG Pattern A (base) | 0.171 | 0.290 | 0.275 | 0.868 |
| 6 | KG Pattern B (base) | 0.258 | 0.279 | 0.168 | 0.869 |
| 7 | KG Pattern A + LoRA (KG-trained) | 0.358 | 0.402 | 0.346 | 0.888 |
| 8 | KG Pattern B + LoRA (KG-B-trained) | 0.353 | 0.410 | 0.334 | 0.890 |
| 9 | RAG + KG Pattern A (base) | 0.314 | 0.427 | 0.355 | 0.891 |
| 10 | RAG + KG Pattern A + LoRA (combined-trained) | 0.414 | 0.440 | 0.293 | 0.901 |
| 11 | RAG + KG Pattern B (base) | 0.269 | 0.296 | 0.191 | 0.872 |
| 12 | RAG + KG Pattern B + LoRA (combined-trained) | 0.429 | 0.478 | 0.394 | 0.903 |

**Key findings:**
- Fine-tuning with the **same prompt format** used at inference is critical. LoRA models trained without RAG/KG context perform poorly when given that context at inference (prompt mismatch).
- **RAG + LoRA (RAG-trained)** is the current best. RAG provides example descriptions from similar images in the exact output format.
- **KG alone underperforms RAG** because organ-level triples are noisy and the task is description generation (observational), not diagnosis. The KG's clinical knowledge (SUGGESTIVE_OF, SITE_OF) doesn't directly map to the output format.
- **KG Pattern B** (draft-then-refine) performs similarly to Pattern A when fine-tuned, as the model already learned to generate good descriptions in one pass.
