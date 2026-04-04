"""
Training script for LoRA fine-tuning on the ENT dataset.

Usage:
    cd medical-benchmark
    python -m baselines.finetune_lora.train \
        --model_path google/medgemma-4b-it \
        --dataset_dir ../dataset \
        --image_dir ../ent_images \
        --split_dir ../splitted_data_id \
        --output_dir ./lora_medgemma \
        --num_epochs 3 \
        --batch_size 4
"""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".."))

from data_loader.dataset import ENTDataset
from models.medgemma_trainer import MedGemmaTrainer
from utils.logger import setup_logger

logger = setup_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train LoRA adapter for ENT VLM")

    # Data paths
    parser.add_argument("--model_path", type=str, default="google/medgemma-4b-it")
    parser.add_argument("--dataset_dir", type=str, required=True,
                        help="Path to annotation JSONs")
    parser.add_argument("--image_dir", type=str, required=True,
                        help="Path to ENT images directory")
    parser.add_argument("--split_dir", type=str, required=True,
                        help="Path to train/test split directory")
    parser.add_argument("--output_dir", type=str, default="./lora_medgemma",
                        help="Directory to save the trained adapter")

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

    # Load dataset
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

    # Create trainer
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
    )


if __name__ == "__main__":
    main()
