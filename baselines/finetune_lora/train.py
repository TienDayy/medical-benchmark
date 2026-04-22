"""
Training script for LoRA fine-tuning on the ENT dataset.

Usage:
    cd medical-benchmark

    # Standard LoRA training (MedGemma)
    python -m baselines.finetune_lora.train \
        --model_path google/medgemma-4b-it \
        --dataset_dir ../dataset \
        --image_dir ../ent_images \
        --split_dir ../splitted_data_id \
        --output_dir ./lora_medgemma \
        --num_epochs 3 \
        --batch_size 4

    # RAG-augmented LoRA training (train with retrieved descriptions in prompt)
    python -m baselines.finetune_lora.train \
        --model_path google/medgemma-4b-it \
        --dataset_dir ../dataset \
        --image_dir ../ent_images \
        --split_dir ../splitted_data_id \
        --output_dir ./lora_medgemma_rag \
        --use_rag \
        --index_path ../faiss_index \
        --top_k 3 \
        --num_epochs 3 \
        --batch_size 4

    # Med3DVLM LoRA training
    python -m baselines.finetune_lora.train \
        --model_path Qwen/Qwen2.5-7B-Instruct \
        --model_type med3dvlm \
        --pretrain_vision_model ./output/DCFormer_SigLIP/pretrained_ViT.bin \
        --pretrain_mm_mlp_adapter ./output/Med3DVLM-pretrain/mm_projector.bin \
        --dataset_dir ../dataset \
        --image_dir ../ent_images \
        --split_dir ../splitted_data_id \
        --output_dir ./lora_med3dvlm \
        --num_epochs 5 \
        --batch_size 8 \
        --learning_rate 5e-5
"""

import argparse
import json
import os
import random
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".."))

from data_loader.dataset import ENTDataset
from models.medgemma_trainer import MedGemmaTrainer
from utils.logger import setup_logger

logger = setup_logger(__name__)


def build_rag_contexts(
    data_points,
    index_path: str,
    metadata_path: str,
    embedding_model: str = "google/medsiglip-448",
    top_k: int = 3,
    device: str = "cuda",
) -> dict[str, str]:
    """
    For each data point, retrieve top-k similar images (excluding itself)
    and format their descriptions as RAG context.

    Returns:
        Dict mapping image_path -> formatted retrieved descriptions string.
    """
    from transformers import AutoModel, AutoProcessor
    import faiss

    logger.info(f"Building RAG contexts (top_k={top_k})...")
    logger.info(f"Loading MedSigLIP from {embedding_model} ...")
    model = AutoModel.from_pretrained(embedding_model).to(device)
    processor = AutoProcessor.from_pretrained(embedding_model)
    model.eval()

    logger.info(f"Loading FAISS index from {index_path} ...")
    index = faiss.read_index(index_path)

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    # Build a set of metadata image paths for fast lookup
    meta_paths = [m["image_path"] for m in metadata]

    rag_contexts = {}
    batch_size = 32

    for start in tqdm(range(0, len(data_points), batch_size), desc="Building RAG contexts"):
        batch = data_points[start : start + batch_size]
        images = [dp.load_image() for dp in batch]

        inputs = processor(images=images, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            outputs = model.get_image_features(**inputs)
            embeddings = outputs.pooler_output
        embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        query_vecs = embeddings.cpu().numpy().astype(np.float32)

        # Retrieve top_k+1 to skip self
        scores, indices = index.search(query_vecs, top_k + 1)

        for i, dp in enumerate(batch):
            lines = []
            count = 0
            for score, idx in zip(scores[i], indices[i]):
                if idx < 0:
                    continue
                # Skip self (same image path)
                if meta_paths[idx] == dp.image_path:
                    continue
                meta = metadata[idx]
                count += 1
                lines.append(
                    f"[Case {count}] ({meta['classification']}, {meta['abnormality_type']}): "
                    f"{meta['description_en']}"
                )
                if count >= top_k:
                    break
            rag_contexts[dp.image_path] = "\n".join(lines)

    # Cleanup MedSigLIP from GPU
    del model
    torch.cuda.empty_cache()
    logger.info(f"Built RAG contexts for {len(rag_contexts)} samples.")
    return rag_contexts


VAL_IDS_CT = ["13061300_200819", "13718891_100325", "21068536", "24200537", "25123317"]


def main():
    parser = argparse.ArgumentParser(description="Train LoRA adapter for VLM")

    # Dataset selection
    parser.add_argument("--dataset", type=str, default="ent",
                        choices=["ent", "ct"],
                        help="Dataset type: 'ent' for ENT endoscopy, 'ct' for CT head & neck")

    # CT data paths
    parser.add_argument("--ct_image_dir", type=str, default=None,
                        help="Path to CT_dataset root (contains train/val/test subdirs)")
    parser.add_argument("--train_mapping", type=str, default=None,
                        help="Path to train_mapping_translated.json (CT)")

    # Model selection
    parser.add_argument("--model_path", type=str, default="google/medgemma-4b-it")
    parser.add_argument("--model_type", type=str, default="auto",
                        choices=["auto", "medgemma", "med3dvlm", "lingshu", "gemma4"],
                        help="Trainer type. 'auto' detects from model_path")

    # Med3DVLM-specific args
    parser.add_argument("--pretrain_vision_model", type=str, default=None,
                        help="Path to pretrained DCFormer weights (Med3DVLM only)")
    parser.add_argument("--pretrain_mm_mlp_adapter", type=str, default=None,
                        help="Path to pretrained projector weights (Med3DVLM only)")
    parser.add_argument("--vision_tower", type=str, default="dcformer",
                        choices=["dcformer", "vit3d"],
                        help="Vision encoder type (Med3DVLM only)")
    parser.add_argument("--mm_projector_type", type=str, default="mixer",
                        choices=["mixer", "mlp", "low_high_mlp", "mhsa"],
                        help="Projector type (Med3DVLM only)")
    parser.add_argument("--model_max_length", type=int, default=512,
                        help="Max sequence length (Med3DVLM only)")
    parser.add_argument("--gradient_checkpointing", action="store_true",
                        help="Enable gradient checkpointing to save memory")

    # ENT data paths
    parser.add_argument("--dataset_dir", type=str, default=None,
                        help="Path to annotation JSONs (ENT)")
    parser.add_argument("--image_dir", type=str, default=None,
                        help="Path to ENT images directory (ENT)")
    parser.add_argument("--split_dir", type=str, default=None,
                        help="Path to train/test split directory (ENT)")
    parser.add_argument("--output_dir", type=str, default="./lora_medgemma",
                        help="Directory to save the trained adapter")

    # RAG-augmented training
    parser.add_argument("--use_rag", action="store_true",
                        help="Train with RAG prompt (retrieved descriptions in prompt)")
    parser.add_argument("--index_path", type=str, default=None,
                        help="Path to FAISS index directory (required if --use_rag)")
    parser.add_argument("--embedding_model", type=str, default="google/medsiglip-448",
                        help="Embedding model for retrieval")
    parser.add_argument("--top_k", type=int, default=3,
                        help="Number of similar images to retrieve")
    parser.add_argument("--encoder_path", type=str, default=None,
                        help="Path to DCFormer_SigLIP encoder (CT RAG)")

    # KG-augmented training
    parser.add_argument("--use_kg", action="store_true",
                        help="Train with KG Pattern A prompt (organ-level triples)")
    parser.add_argument("--use_kg_b", action="store_true",
                        help="Train with KG Pattern B prompt (draft + entity triples)")
    parser.add_argument("--kg_path", type=str, default=None,
                        help="Path to KG JSON file (required if --use_kg or --use_kg_b)")
    parser.add_argument("--kg_top_k", type=int, default=10,
                        help="Number of KG triples to include in prompt")
    parser.add_argument("--drafts_path", type=str, default=None,
                        help="Path to pre-generated drafts JSON (required if --use_kg_b)")

    # LoRA config
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    # Training config
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--max_grad_norm", type=float, default=0.3)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=50)
    parser.add_argument("--save_strategy", type=str, default="epoch")
    parser.add_argument("--val_ratio", type=float, default=0.1,
                        help="Fraction of train set to use as validation")
    parser.add_argument("--val_subset_size", type=int, default=200)
    parser.add_argument("--report_to", type=str, default="tensorboard")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.use_rag and not args.index_path:
        parser.error("--index_path is required when --use_rag is set")
    if args.use_kg and not args.kg_path:
        parser.error("--kg_path is required when --use_kg is set")
    if args.use_kg_b and (not args.kg_path or not args.drafts_path):
        parser.error("--kg_path and --drafts_path are required when --use_kg_b is set")

    # ---- CT dataset path ----
    if args.dataset == "ct":
        from data_loader.ct_dataset import CTDataset
        from models.med3dvlm_trainer import Med3DVLMTrainer

        logger.info("Loading CT dataset...")
        dataset = CTDataset(
            image_dir=args.ct_image_dir,
            test_mapping_path=None,
            train_mapping_path=args.train_mapping,
        )
        all_train_data = dataset.get_train_data()

        # Split using known MasHene val IDs; fall back to random split
        # (seeded) when those IDs don't appear in this dataset.
        val_data = [dp for dp in all_train_data if dp.image_id in VAL_IDS_CT]
        train_data = [dp for dp in all_train_data if dp.image_id not in VAL_IDS_CT]
        if len(val_data) == 0 and len(all_train_data) > 0:
            logger.info(
                "No MasHene val IDs matched — using random split "
                f"(val_ratio={args.val_ratio}, seed={args.seed})."
            )
            random.seed(args.seed)
            shuffled = list(all_train_data)
            random.shuffle(shuffled)
            val_size = max(1, int(len(shuffled) * args.val_ratio))
            val_data = shuffled[:val_size]
            train_data = shuffled[val_size:]
        logger.info(f"Train: {len(train_data)} samples, Val: {len(val_data)} samples")

        trainer = Med3DVLMTrainer(
            model_path=args.model_path,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            learning_rate=args.learning_rate,
            warmup_ratio=args.warmup_ratio,
            max_grad_norm=args.max_grad_norm,
            model_max_length=args.model_max_length,
            logging_steps=args.logging_steps,
            eval_steps=args.eval_steps,
            save_strategy=args.save_strategy,
            report_to=args.report_to,
            gradient_checkpointing=args.gradient_checkpointing,
        )

        # Build RAG contexts for CT if enabled
        ct_rag_contexts = None
        if args.use_rag and args.index_path:
            logger.info("Building CT RAG contexts from FAISS index...")
            import faiss as _faiss
            ct_index = _faiss.read_index(os.path.join(args.index_path, "index.faiss"))
            with open(os.path.join(args.index_path, "metadata.json"), "r") as _f:
                ct_metadata = json.load(_f)

            # We need the encoder to embed each training volume
            from baselines.rag_retrieval.retriever import CTImageRetriever
            ct_retriever = CTImageRetriever(
                index_path=os.path.join(args.index_path, "index.faiss"),
                metadata_path=os.path.join(args.index_path, "metadata.json"),
                encoder_path=args.encoder_path,
                device="cuda",
            )
            ct_rag_contexts = {}
            for dp in tqdm(all_train_data, desc="Building CT RAG contexts"):
                retrieved = ct_retriever.retrieve(dp.image_path, top_k=args.top_k + 1)
                # Exclude self
                lines = []
                count = 0
                for r in retrieved:
                    if r["image_id"] == dp.image_id:
                        continue
                    count += 1
                    lines.append(f"[Case {count}]: {r['conclusion']}")
                    if count >= args.top_k:
                        break
                ct_rag_contexts[dp.image_id] = "\n".join(lines)
            del ct_retriever
            torch.cuda.empty_cache()
            logger.info(f"Built CT RAG contexts for {len(ct_rag_contexts)} samples.")

        trainer.train_ct(
            train_data=train_data,
            val_data=val_data,
            merged_model_path=args.model_path,
            output_dir=args.output_dir,
            rag_contexts=ct_rag_contexts,
        )
        return

    # ---- ENT dataset path ----
    logger.info("Loading ENT dataset...")
    dataset = ENTDataset(
        dataset_dir=args.dataset_dir,
        image_dir=args.image_dir,
        split_dir=args.split_dir,
    )
    all_train_data = dataset.get_train_data()

    # Split train into train + val (test set is never seen during training)
    random.seed(args.seed)
    random.shuffle(all_train_data)
    val_size = int(len(all_train_data) * args.val_ratio)
    val_data = all_train_data[:val_size]
    train_data = all_train_data[val_size:]
    logger.info(f"Train: {len(train_data)} samples, Val (from train split): {len(val_data)} samples")

    # Build RAG contexts if enabled
    rag_contexts = None
    if args.use_rag:
        logger.info("RAG-augmented training enabled.")
        rag_contexts = build_rag_contexts(
            data_points=all_train_data,
            index_path=os.path.join(args.index_path, "index.faiss"),
            metadata_path=os.path.join(args.index_path, "metadata.json"),
            embedding_model=args.embedding_model,
            top_k=args.top_k,
        )

    # Build KG contexts if enabled
    kg_contexts = None
    if args.use_kg:
        logger.info("KG Pattern A augmented training enabled.")
        from baselines.knowledge_graph.kg_retriever import KGRetriever
        kg_retriever = KGRetriever(args.kg_path)
        kg_contexts = {}
        for dp in all_train_data:
            triples = kg_retriever.retrieve_by_organ(dp.organ, top_k=args.kg_top_k)
            kg_contexts[dp.image_path] = KGRetriever.format_triples_for_prompt(triples)
        logger.info(f"Built KG contexts for {len(kg_contexts)} samples.")

    # Build KG Pattern B contexts (draft + entity-based triples)
    kg_b_contexts = None
    if args.use_kg_b:
        logger.info("KG Pattern B augmented training enabled.")
        from baselines.knowledge_graph.kg_retriever import KGRetriever
        kg_retriever = KGRetriever(args.kg_path)
        with open(args.drafts_path, "r") as f:
            drafts = json.load(f)
        logger.info(f"Loaded {len(drafts)} pre-generated drafts.")
        kg_b_contexts = {}
        for dp in all_train_data:
            draft = drafts.get(dp.image_path, "")
            if not draft:
                continue
            entities = kg_retriever.extract_entities_from_text(draft)
            triples = kg_retriever.retrieve_by_entities(entities, organ=dp.organ, top_k=args.kg_top_k)
            kg_context = KGRetriever.format_triples_for_prompt(triples)
            kg_b_contexts[dp.image_path] = {"draft": draft, "kg_context": kg_context}
        logger.info(f"Built KG Pattern B contexts for {len(kg_b_contexts)} samples.")

    # Detect model type
    model_type = args.model_type
    if model_type == "auto":
        config_path = os.path.join(args.model_path, "config.json")
        if os.path.exists(config_path):
            import json as _json
            with open(config_path, "r") as _f:
                _cfg = _json.load(_f)
            if _cfg.get("model_type") == "vlm_qwen":
                model_type = "med3dvlm"
            elif _cfg.get("model_type") == "qwen2_5_vl":
                model_type = "lingshu"
        lower = args.model_path.lower()
        if model_type == "auto" and "med3dvlm" in lower:
            model_type = "med3dvlm"
        if model_type == "auto" and "lingshu" in lower:
            model_type = "lingshu"
        # MUST check medgemma before gemma-4 because "medgemma-4b-it"
        # contains the substring "gemma-4".
        if model_type == "auto" and "medgemma" in lower:
            model_type = "medgemma"
        if model_type == "auto" and "gemma-4" in lower:
            model_type = "gemma4"
        if model_type == "auto":
            model_type = "medgemma"

    # Create trainer
    if model_type == "med3dvlm":
        from models.med3dvlm_trainer import Med3DVLMTrainer

        trainer = Med3DVLMTrainer(
            model_path=args.model_path,
            pretrain_vision_model=args.pretrain_vision_model,
            pretrain_mm_mlp_adapter=args.pretrain_mm_mlp_adapter,
            vision_tower=args.vision_tower,
            mm_projector_type=args.mm_projector_type,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            learning_rate=args.learning_rate,
            warmup_ratio=args.warmup_ratio,
            max_grad_norm=args.max_grad_norm,
            model_max_length=args.model_max_length,
            logging_steps=args.logging_steps,
            eval_steps=args.eval_steps,
            save_strategy=args.save_strategy,
            report_to=args.report_to,
            gradient_checkpointing=args.gradient_checkpointing,
        )
    elif model_type == "lingshu":
        from models.lingshu_trainer import LingshuTrainer

        trainer = LingshuTrainer(
            model_path=args.model_path,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            learning_rate=args.learning_rate,
            warmup_ratio=args.warmup_ratio,
            max_grad_norm=args.max_grad_norm,
            max_length=args.model_max_length,
            logging_steps=args.logging_steps,
            eval_steps=args.eval_steps,
            save_strategy=args.save_strategy,
            report_to=args.report_to,
            gradient_checkpointing=args.gradient_checkpointing,
        )
    elif model_type == "gemma4":
        from models.gemma4_trainer import Gemma4Trainer

        trainer = Gemma4Trainer(
            model_path=args.model_path,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            learning_rate=args.learning_rate,
            warmup_ratio=args.warmup_ratio,
            max_grad_norm=args.max_grad_norm,
            logging_steps=args.logging_steps,
            eval_steps=args.eval_steps,
            save_strategy=args.save_strategy,
            val_subset_size=args.val_subset_size,
            report_to=args.report_to,
        )
    else:
        trainer = MedGemmaTrainer(
            model_path=args.model_path,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            learning_rate=args.learning_rate,
            warmup_ratio=args.warmup_ratio,
            max_grad_norm=args.max_grad_norm,
            logging_steps=args.logging_steps,
            eval_steps=args.eval_steps,
            save_strategy=args.save_strategy,
            val_subset_size=args.val_subset_size,
            report_to=args.report_to,
        )

    # Train
    trainer.train(
        train_data=train_data,
        val_data=val_data,
        output_dir=args.output_dir,
        rag_contexts=rag_contexts,
        kg_contexts=kg_contexts,
        kg_b_contexts=kg_b_contexts,
    )


if __name__ == "__main__":
    main()
