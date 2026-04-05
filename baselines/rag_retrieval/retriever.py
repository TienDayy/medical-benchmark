"""
Image retriever using MedSigLIP embeddings + FAISS for similarity search.
"""

import json
import numpy as np
import faiss
import torch
from transformers import AutoModel, AutoProcessor
from PIL import Image

from utils.logger import setup_logger

logger = setup_logger(__name__)


class ImageRetriever:
    """Retrieves similar images from a FAISS index built from MedSigLIP embeddings."""

    def __init__(
        self,
        index_path: str,
        metadata_path: str,
        embedding_model: str = "google/medsiglip-448",
        device: str = "cuda",
    ):
        self.device = device

        # Load MedSigLIP for query encoding
        logger.info(f"Loading MedSigLIP from {embedding_model} ...")
        self.model = AutoModel.from_pretrained(embedding_model).to(device)
        self.processor = AutoProcessor.from_pretrained(embedding_model)
        self.model.eval()

        # Load FAISS index
        logger.info(f"Loading FAISS index from {index_path} ...")
        self.index = faiss.read_index(index_path)
        logger.info(f"Index contains {self.index.ntotal} vectors.")

        # Load metadata (descriptions, organs, etc.)
        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

    def _encode_image(self, image: Image.Image) -> np.ndarray:
        """Encode a single image to a normalized embedding vector."""
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.get_image_features(**inputs)
            embedding = outputs.pooler_output
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        return embedding.cpu().numpy().astype(np.float32)

    def retrieve(self, image: Image.Image, top_k: int = 3) -> list[dict]:
        """
        Retrieve top-k similar images for a query image.

        Returns:
            List of dicts with keys: image_path, description_en, organ,
            classification, abnormality_type, score
        """
        query_vec = self._encode_image(image)
        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            meta = self.metadata[idx]
            results.append({
                "image_path": meta["image_path"],
                "description_en": meta["description_en"],
                "organ": meta["organ"],
                "classification": meta["classification"],
                "abnormality_type": meta["abnormality_type"],
                "score": float(score),
            })
        return results
