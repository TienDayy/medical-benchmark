"""
Builds a FAISS vector index from training set images using MedSigLIP embeddings.

Usage:
    python -m baselines.rag_retrieval.index_builder \
        --dataset_dir ../dataset \
        --image_dir ../ent_images \
        --split_dir ../splitted_data_id \
        --output_dir ../faiss_index
"""

import argparse
import json
import os
import sys

import numpy as np
import faiss
import torch
from transformers import AutoModel, AutoProcessor
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from data_loader.dataset import ENTDataset
from utils.logger import setup_logger

logger = setup_logger(__name__)


def build_index(
    dataset_dir: str,
    image_dir: str,
    split_dir: str,
    output_dir: str,
    embedding_model: str = "google/medsiglip-448",
    batch_size: int = 32,
    device: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)

    # Load training data
    logger.info("Loading training data...")
    dataset = ENTDataset(
        dataset_dir=dataset_dir,
        image_dir=image_dir,
        split_dir=split_dir,
    )
    train_data = dataset.get_train_data()
    logger.info(f"Loaded {len(train_data)} training samples.")

    # Load MedSigLIP
    logger.info(f"Loading MedSigLIP from {embedding_model} ...")
    model = AutoModel.from_pretrained(embedding_model).to(device)
    processor = AutoProcessor.from_pretrained(embedding_model)
    model.eval()

    # Encode all training images in batches
    logger.info("Encoding training images...")
    all_embeddings = []
    metadata = []

    for start in tqdm(range(0, len(train_data), batch_size), desc="Encoding"):
        batch = train_data[start : start + batch_size]
        images = [dp.load_image() for dp in batch]

        inputs = processor(images=images, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            outputs = model.get_image_features(**inputs)
            embeddings = outputs.pooler_output

        # L2 normalize
        embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        all_embeddings.append(embeddings.cpu().numpy().astype(np.float32))

        for dp in batch:
            metadata.append({
                "image_path": dp.image_path,
                "description_en": dp.description_en,
                "organ": dp.organ,
                "classification": dp.classification,
                "abnormality_type": dp.abnormality_type,
            })

    # Stack all embeddings
    all_embeddings = np.vstack(all_embeddings)
    dim = all_embeddings.shape[1]
    logger.info(f"Embedding shape: {all_embeddings.shape} (dim={dim})")

    # Build FAISS index (Inner Product on normalized vectors = cosine similarity)
    index = faiss.IndexFlatIP(dim)
    index.add(all_embeddings)
    logger.info(f"FAISS index built with {index.ntotal} vectors.")

    # Save
    index_path = os.path.join(output_dir, "index.faiss")
    metadata_path = os.path.join(output_dir, "metadata.json")

    faiss.write_index(index, index_path)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    logger.info(f"Index saved to {index_path}")
    logger.info(f"Metadata saved to {metadata_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build FAISS index for RAG retrieval")
    parser.add_argument("--embedding_model", type=str, default="google/medsiglip-448")
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--split_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./faiss_index")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    build_index(
        dataset_dir=args.dataset_dir,
        image_dir=args.image_dir,
        split_dir=args.split_dir,
        output_dir=args.output_dir,
        embedding_model=args.embedding_model,
        batch_size=args.batch_size,
        device=args.device,
    )
