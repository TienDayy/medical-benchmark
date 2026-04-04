"""
Training script for LoRA fine-tuning on the ENT dataset.

Usage:
    python -m baselines.finetune_lora.train \
        --model_path <base_model> \
        --dataset_dir <dataset_dir> \
        --image_dir <image_dir> \
        --split_dir <split_dir> \
        --output_dir <adapter_output>
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoProcessor, TrainingArguments
from peft import LoraConfig, get_peft_model

from data_loader.dataset import ENTDataset
from utils.logger import setup_logger

logger = setup_logger(__name__)


def train_lora(
    model_path: str,
    dataset_dir: str,
    image_dir: str,
    split_dir: str,
    output_dir: str,
    lora_r: int = 16,
    lora_alpha: int = 32,
    num_epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
):
    # TODO: Load dataset, configure LoRA, train, save adapter
    pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LoRA adapter for ENT VLM")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--split_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./lora_adapter")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    args = parser.parse_args()

    train_lora(
        model_path=args.model_path,
        dataset_dir=args.dataset_dir,
        image_dir=args.image_dir,
        split_dir=args.split_dir,
        output_dir=args.output_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
