"""
Generate draft descriptions for all training samples using base MedGemma.
These drafts are used for Pattern B (draft-then-refine) LoRA training.

Usage:
    cd medical-benchmark
    python -m baselines.knowledge_graph.generate_drafts \
        --model_path google/medgemma-4b-it \
        --dataset_dir ../dataset \
        --image_dir ../ent_images \
        --split_dir ../splitted_data_id \
        --output_path ./kg_data/train_drafts.json \
        --batch_size 4
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from data_loader.dataset import ENTDataset
from models.medgemma import MedGemmaInference
from prompts.prompt_templates import PromptTemplates
from utils.logger import setup_logger

logger = setup_logger(__name__)

SYSTEM_PROMPT = (
    "You are an expert ENT (Ear, Nose, and Throat) physician. "
    "Provide detailed clinical descriptions of endoscopic images."
)


def main():
    parser = argparse.ArgumentParser(description="Generate draft descriptions for Pattern B training")
    parser.add_argument("--model_path", type=str, default="google/medgemma-4b-it")
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--split_dir", type=str, required=True)
    parser.add_argument("--output_path", type=str, default="./kg_data/train_drafts.json")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    # Load training data
    logger.info("Loading training data...")
    dataset = ENTDataset(
        dataset_dir=args.dataset_dir,
        image_dir=args.image_dir,
        split_dir=args.split_dir,
    )
    train_data = dataset.get_train_data()
    logger.info(f"Total training samples: {len(train_data)}")

    # Load progress if exists (resumable)
    drafts = {}
    if os.path.exists(args.output_path):
        with open(args.output_path, "r") as f:
            drafts = json.load(f)
        logger.info(f"Resuming: {len(drafts)} drafts already generated")

    remaining = [dp for dp in train_data if dp.image_path not in drafts]
    if not remaining:
        logger.info("All drafts already generated.")
        return

    logger.info(f"Remaining: {len(remaining)} samples")

    # Load model
    logger.info("Loading model...")
    model = MedGemmaInference(
        model_path=args.model_path,
        device=args.device,
        batch_size=args.batch_size,
    )

    # Generate drafts in batches
    total = len(remaining)
    for start in range(0, total, args.batch_size):
        end = min(start + args.batch_size, total)
        batch = remaining[start:end]
        logger.info(f"Batch {start+1}-{end}/{total}")

        images = [dp.load_image() for dp in batch]
        prompts = [
            PromptTemplates.format_direct_inference(
                organ=dp.organ,
                classification=dp.classification,
            )
            for dp in batch
        ]

        preds = model.batch_call(images, prompts, system_prompt=SYSTEM_PROMPT)

        for dp, pred in zip(batch, preds):
            drafts[dp.image_path] = pred

        # Save after each batch
        os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
        with open(args.output_path, "w", encoding="utf-8") as f:
            json.dump(drafts, f, ensure_ascii=False, indent=2)

    logger.info(f"Done. {len(drafts)} drafts saved to {args.output_path}")


if __name__ == "__main__":
    main()
