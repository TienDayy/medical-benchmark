"""
Image retriever using MedSigLIP / DCFormer_SigLIP embeddings + FAISS.

Supports:
  - ENT 2D images via MedSigLIP (ImageRetriever)
  - CT 3D volumes via DCFormer_SigLIP (CTImageRetriever)
"""

import json
import os
import sys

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


class CTImageRetriever:
    """Retrieves similar CT volumes from a FAISS index built with DCFormer_SigLIP."""

    def __init__(
        self,
        index_path: str,
        metadata_path: str,
        encoder_path: str,
        device: str = "cuda",
    ):
        self.device = device

        # Register DEC_CLIP model class
        med3dvlm_path = os.environ.get(
            "MED3DVLM_PATH",
            os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "..", "Med3DVLM",
            ),
        )
        if med3dvlm_path not in sys.path:
            sys.path.insert(0, med3dvlm_path)
        from src.model.CLIP import DEC_CLIP  # noqa: F401

        from transformers import AutoConfig
        from safetensors.torch import load_file as _load_sf
        from src.model.CLIP import DEC_CLIP as _DEC_CLIP
        logger.info(f"Loading DCFormer_SigLIP from {encoder_path} ...")
        _cfg = AutoConfig.from_pretrained(encoder_path, trust_remote_code=True)
        self.encoder = _DEC_CLIP(_cfg)
        _wt = os.path.join(encoder_path, "model.safetensors")
        if os.path.exists(_wt):
            _sd = _load_sf(_wt)
        else:
            import glob as _glob
            _sd = torch.load(_glob.glob(os.path.join(encoder_path, "*.bin"))[0], map_location="cpu")
        self.encoder.load_state_dict(_sd, strict=False)
        self.encoder = self.encoder.to(device)
        self.encoder.eval()

        # Preprocessing
        import monai.transforms as mtf
        self.transform = mtf.Compose([
            mtf.CropForeground(allow_smaller=True),
            mtf.Resize(spatial_size=[128, 256, 256], mode="bilinear"),
            mtf.ToTensor(dtype=torch.float),
        ])

        # Load FAISS index
        logger.info(f"Loading FAISS index from {index_path} ...")
        self.index = faiss.read_index(index_path)
        logger.info(f"Index contains {self.index.ntotal} vectors.")

        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

    def _encode_volume(self, nrrd_path: str) -> np.ndarray:
        """Encode a 3D NRRD volume to a normalized embedding."""
        import SimpleITK as sitk

        image = sitk.ReadImage(nrrd_path)
        arr = sitk.GetArrayFromImage(image).astype(np.float32)
        arr = np.expand_dims(arr, axis=0)
        arr = arr - arr.min()
        arr = arr / np.clip(arr.max(), a_min=1e-8, a_max=None)
        vol = self.transform(arr).unsqueeze(0).to(self.device)

        with torch.no_grad():
            emb = self.encoder.encode_image(vol)
        return emb.cpu().numpy().astype(np.float32)

    def retrieve(self, nrrd_path: str, top_k: int = 3) -> list[dict]:
        """Retrieve top-k similar CT volumes for a query volume.

        Returns:
            List of dicts with keys: image_id, image_path, conclusion, score
        """
        query_vec = self._encode_volume(nrrd_path)
        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            meta = self.metadata[idx]
            results.append({
                "image_id": meta["image_id"],
                "image_path": meta["image_path"],
                "conclusion": meta["conclusion"],
                "score": float(score),
            })
        return results
