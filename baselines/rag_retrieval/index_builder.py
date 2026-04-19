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


def build_ct_index(
    ct_image_dir: str,
    train_mapping_path: str,
    encoder_path: str,
    output_dir: str,
    device: str = "cuda",
):
    """Build a FAISS index from CT training volumes using DCFormer_SigLIP.

    Args:
        ct_image_dir: Root of CT_dataset (contains train/val/test subdirs).
        train_mapping_path: Path to train_mapping_translated.json.
        encoder_path: Path to DCFormer_SigLIP model.
        output_dir: Where to save index.faiss and metadata.json.
    """
    import SimpleITK as sitk
    import monai.transforms as mtf

    os.makedirs(output_dir, exist_ok=True)

    # Load CT dataset (train only — exclude val IDs used for validation)
    from data_loader.ct_dataset import CTDataset
    dataset = CTDataset(
        image_dir=ct_image_dir,
        test_mapping_path=None,
        train_mapping_path=train_mapping_path,
    )
    train_data = dataset.get_train_data()
    logger.info(f"Loaded {len(train_data)} CT training samples.")

    # Load DCFormer_SigLIP
    sys.path.insert(0, os.environ.get(
        "MED3DVLM_PATH",
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "..", "Med3DVLM"),
    ))
    from src.model.CLIP import DEC_CLIP  # noqa: F401
    from transformers import AutoModel
    from transformers import AutoConfig
    from safetensors.torch import load_file
    logger.info(f"Loading DCFormer_SigLIP from {encoder_path} ...")
    config = AutoConfig.from_pretrained(encoder_path, trust_remote_code=True)
    # Build model on CPU first to avoid meta device conflict
    encoder = DEC_CLIP(config)
    # Load weights
    weights_path = os.path.join(encoder_path, "model.safetensors")
    if os.path.exists(weights_path):
        state_dict = load_file(weights_path)
    else:
        import glob
        pt_files = glob.glob(os.path.join(encoder_path, "*.bin"))
        state_dict = torch.load(pt_files[0], map_location="cpu")
    encoder.load_state_dict(state_dict, strict=False)
    encoder = encoder.to(device)
    encoder.eval()

    # Preprocessing (matches Med3DVLM training pipeline)
    transform = mtf.Compose([
        mtf.CropForeground(allow_smaller=True),
        mtf.Resize(spatial_size=[128, 256, 256], mode="bilinear"),
        mtf.ToTensor(dtype=torch.float),
    ])

    # Encode all training volumes
    logger.info("Encoding CT training volumes...")
    all_embeddings = []
    metadata = []

    for dp in tqdm(train_data, desc="Encoding"):
        image = sitk.ReadImage(dp.image_path)
        arr = sitk.GetArrayFromImage(image).astype(np.float32)
        arr = np.expand_dims(arr, axis=0)  # (1, D, H, W)
        arr = arr - arr.min()
        arr = arr / np.clip(arr.max(), a_min=1e-8, a_max=None)
        vol = transform(arr).unsqueeze(0).to(device)  # (1, 1, 128, 256, 256)

        with torch.no_grad():
            emb = encoder.encode_image(vol)  # (1, dim), already L2-normalized
        all_embeddings.append(emb.cpu().numpy().astype(np.float32))
        metadata.append({
            "image_id": dp.image_id,
            "image_path": dp.image_path,
            "conclusion": dp.conclusion,
        })

    all_embeddings = np.vstack(all_embeddings)
    dim = all_embeddings.shape[1]
    logger.info(f"Embedding shape: {all_embeddings.shape} (dim={dim})")

    # Build FAISS index
    index = faiss.IndexFlatIP(dim)
    index.add(all_embeddings)
    logger.info(f"FAISS index built with {index.ntotal} vectors.")

    # Save
    index_path = os.path.join(output_dir, "index.faiss")
    metadata_path = os.path.join(output_dir, "metadata.json")
    faiss.write_index(index, index_path)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    logger.info(f"CT index saved to {index_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build FAISS index for RAG retrieval")
    parser.add_argument("--dataset", type=str, default="ent", choices=["ent", "ct"])
    parser.add_argument("--embedding_model", type=str, default="google/medsiglip-448")
    parser.add_argument("--dataset_dir", type=str, default=None)
    parser.add_argument("--image_dir", type=str, default=None)
    parser.add_argument("--split_dir", type=str, default=None)
    parser.add_argument("--ct_image_dir", type=str, default=None)
    parser.add_argument("--train_mapping", type=str, default=None)
    parser.add_argument("--encoder_path", type=str, default=None,
                        help="Path to DCFormer_SigLIP (CT only)")
    parser.add_argument("--output_dir", type=str, default="./faiss_index")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if args.dataset == "ct":
        build_ct_index(
            ct_image_dir=args.ct_image_dir,
            train_mapping_path=args.train_mapping,
            encoder_path=args.encoder_path,
            output_dir=args.output_dir,
            device=args.device,
        )
    else:
        build_index(
            dataset_dir=args.dataset_dir,
            image_dir=args.image_dir,
            split_dir=args.split_dir,
            output_dir=args.output_dir,
            embedding_model=args.embedding_model,
            batch_size=args.batch_size,
            device=args.device,
        )
