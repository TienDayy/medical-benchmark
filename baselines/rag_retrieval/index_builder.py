"""
Builds a FAISS vector index from training set images using CLIP embeddings.

Usage:
    python -m baselines.rag_retrieval.index_builder \
        --clip_model_path <clip_model> \
        --dataset_dir <dataset_dir> \
        --image_dir <image_dir> \
        --split_dir <split_dir> \
        --output_dir <index_output>
"""

import argparse
import json
import numpy as np
import faiss
from transformers import CLIPModel, CLIPProcessor
from PIL import Image

from data_loader.dataset import ENTDataset
from utils.logger import setup_logger

logger = setup_logger(__name__)


def build_index(
    clip_model_path: str,
    dataset_dir: str,
    image_dir: str,
    split_dir: str,
    output_dir: str,
):
    # TODO: Load train data, encode all images with CLIP, build FAISS index, save
    pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build FAISS index for RAG retrieval")
    parser.add_argument("--clip_model_path", type=str, default="openai/clip-vit-large-patch14")
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--split_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./faiss_index")
    args = parser.parse_args()

    build_index(
        clip_model_path=args.clip_model_path,
        dataset_dir=args.dataset_dir,
        image_dir=args.image_dir,
        split_dir=args.split_dir,
        output_dir=args.output_dir,
    )
