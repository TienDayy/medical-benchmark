"""
KG Pattern C — Image-Grounded Knowledge Graph retrieval.

Unlike Patterns A (organ-label lookup) and B (draft entity extraction), this
retriever anchors the KG query **directly on the test image**:

    image --MedSigLIP--> image embedding
    for each Anatomy node in the KG:
        text_emb = MedSigLIP.text(anatomy_string)     [precomputed, cached]
    anchors = top-N anatomies by cos(image_emb, text_emb)
    for each anchor A:
        walk KG to depth 2:  A -> findings -> {modifiers, diseases}
    rank triples by sim(anchor) * log(1 + count)
    take top-K

No draft needed (vs. Pattern B). No 2nd VLM pass. Single MedSigLIP image
forward per sample + tiny numpy dot-product over 371 anatomies + graph walk.

Drops in alongside existing KGInference — same BaseMethod interface.
"""

import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from baselines.base_method import BaseMethod
from baselines.knowledge_graph.kg_retriever import KGRetriever
from data_loader.dataset import DataPoint
from models.base_model import BaseModelInference
from prompts.prompt_templates import PromptTemplates
from utils.logger import setup_logger

logger = setup_logger(__name__)


class KGImageGroundedRetriever:
    """Image-grounded KG retriever. Composes a KGRetriever + MedSigLIP."""

    def __init__(
        self,
        kg_path: str,
        embedding_model: str = "google/medsiglip-448",
        cache_path: str | None = None,
        device: str = "cuda",
    ):
        self.device = device
        self.embedding_model_name = embedding_model

        # Base triple-store + indexes
        self.kg = KGRetriever(kg_path)

        # Collect unique Anatomy nodes (head or tail where type == 'Anatomy')
        anatomy_set: set[str] = set()
        for t in self.kg.triples:
            if t.get("head_type") == "Anatomy":
                anatomy_set.add(t["head"])
            if t.get("tail_type") == "Anatomy":
                anatomy_set.add(t["tail"])
        self.anatomies: list[str] = sorted(anatomy_set)
        logger.info(f"Collected {len(self.anatomies)} unique Anatomy nodes.")

        # Load MedSigLIP (lazy — only image + text features, not generator)
        from transformers import AutoModel, AutoProcessor
        logger.info(f"Loading MedSigLIP text/image encoder from {embedding_model} ...")
        self._ml_model = AutoModel.from_pretrained(embedding_model).to(device)
        self._ml_model.eval()
        self._ml_proc = AutoProcessor.from_pretrained(embedding_model)

        # Load or build cached anatomy text embeddings
        if cache_path is None:
            cache_path = os.path.join(
                os.path.dirname(kg_path), "anatomy_text_embeddings.npz"
            )
        self.cache_path = cache_path

        if Path(cache_path).exists():
            logger.info(f"Loading cached anatomy embeddings from {cache_path} ...")
            blob = np.load(cache_path, allow_pickle=True)
            cached_names = list(blob["names"])
            cached_emb = blob["embeddings"]
            if cached_names == self.anatomies:
                self._anatomy_emb = cached_emb
                logger.info(f"Loaded {len(cached_names)} cached text embeddings.")
            else:
                logger.info("Cache name mismatch — recomputing.")
                self._anatomy_emb = self._encode_anatomy_texts()
                self._save_cache()
        else:
            self._anatomy_emb = self._encode_anatomy_texts()
            self._save_cache()

    # ------------------------------------------------------------------ #
    #  Anatomy text embedding
    # ------------------------------------------------------------------ #

    @staticmethod
    def _as_tensor(out):
        """MedSigLIP's get_{text,image}_features sometimes returns a tensor
        and sometimes a BaseModelOutputWithPooling wrapper; unify."""
        if isinstance(out, torch.Tensor):
            return out
        for attr in ("pooler_output", "last_hidden_state"):
            if hasattr(out, attr):
                t = getattr(out, attr)
                if t is not None:
                    # pooler_output is (B, D); last_hidden_state is (B, T, D) — mean-pool
                    return t if t.ndim == 2 else t.mean(dim=1)
        raise TypeError(f"Unrecognised feature output type: {type(out)}")

    @torch.inference_mode()
    def _encode_anatomy_texts(self) -> np.ndarray:
        logger.info(f"Encoding {len(self.anatomies)} anatomy texts with MedSigLIP ...")
        all_emb = []
        batch = 128
        for i in range(0, len(self.anatomies), batch):
            chunk = self.anatomies[i : i + batch]
            inputs = self._ml_proc(text=chunk, return_tensors="pt",
                                   padding="max_length").to(self.device)
            feats = self._as_tensor(self._ml_model.get_text_features(**inputs))
            feats = feats / feats.norm(dim=-1, keepdim=True)
            all_emb.append(feats.cpu().numpy().astype(np.float32))
        emb = np.concatenate(all_emb, axis=0)
        logger.info(f"Text embeddings shape: {emb.shape}")
        return emb

    def _save_cache(self):
        np.savez(
            self.cache_path,
            names=np.array(self.anatomies, dtype=object),
            embeddings=self._anatomy_emb,
        )
        logger.info(f"Saved anatomy embeddings cache → {self.cache_path}")

    # ------------------------------------------------------------------ #
    #  Image → anchor anatomies
    # ------------------------------------------------------------------ #

    @torch.inference_mode()
    def _score_image(self, image: Image.Image) -> np.ndarray:
        """Return a 1-D array of cosine similarities over all anatomies."""
        inputs = self._ml_proc(images=image, return_tensors="pt").to(self.device)
        feats = self._as_tensor(self._ml_model.get_image_features(**inputs))
        feats = feats / feats.norm(dim=-1, keepdim=True)
        img_vec = feats.cpu().numpy().astype(np.float32)[0]  # (D,)
        return self._anatomy_emb @ img_vec                   # (#anatomies,)

    # ------------------------------------------------------------------ #
    #  Graph walk from anchor anatomies
    # ------------------------------------------------------------------ #

    DEPTH1_RELATIONS = ("HAS_FINDING", "PART_OF", "SITE_OF")
    DEPTH2_RELATIONS = ("MODIFIED_BY", "SUGGESTIVE_OF")

    def _walk_from_anchor(
        self,
        anchor: str,
        organ: str | None,
    ) -> list[dict]:
        """Collect triples reachable within 2 hops from the anchor anatomy."""
        found: dict[tuple, dict] = {}

        # Depth 1: triples where anchor is head, filtered by relation type
        for t in self.kg._by_head.get(anchor, []):
            if t["relation"] not in self.DEPTH1_RELATIONS:
                continue
            if organ and t["organ"] not in (organ, "general"):
                continue
            key = (t["head"], t["relation"], t["tail"])
            found[key] = t

        # Depth 2: for each finding reached at depth 1, pull its modifiers
        # and clinical implications.
        depth1_findings = {
            t["tail"] for t in found.values()
            if t["relation"] == "HAS_FINDING"
        }
        for f in depth1_findings:
            for t in self.kg._by_head.get(f, []):
                if t["relation"] not in self.DEPTH2_RELATIONS:
                    continue
                if organ and t["organ"] not in (organ, "general"):
                    continue
                key = (t["head"], t["relation"], t["tail"])
                if key not in found:
                    found[key] = t

        return list(found.values())

    # ------------------------------------------------------------------ #
    #  Public retrieve
    # ------------------------------------------------------------------ #

    def retrieve(
        self,
        image: Image.Image,
        organ: str | None = None,
        n_anchors: int = 3,
        top_k: int = 15,
    ) -> dict:
        """Returns a dict with 'anchors', 'subgraph', 'subgraph_text'.

        - anchors: [(anatomy_name, image_similarity_float), ...]
        - subgraph: [triple_dict, ...] ranked, length <= top_k
        - subgraph_text: formatted string suitable for prompting
        """
        # Score image against every Anatomy node
        sims = self._score_image(image)
        # Top-N anchor anatomies
        top_idx = np.argsort(-sims)[:n_anchors]
        anchors = [(self.anatomies[i], float(sims[i])) for i in top_idx]

        # Walk + rank
        all_triples: list[tuple[float, dict, str]] = []
        seen_keys: set[tuple] = set()
        for anchor_name, anchor_sim in anchors:
            triples = self._walk_from_anchor(anchor_name, organ=organ)
            for t in triples:
                key = (t["head"], t["relation"], t["tail"])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                weight = anchor_sim * np.log1p(t.get("count", 1))
                all_triples.append((weight, t, anchor_name))

        all_triples.sort(key=lambda x: -x[0])
        top_triples = [t for _, t, _ in all_triples[:top_k]]

        subgraph_text = self.format_subgraph(anchors, top_triples)

        return {
            "anchors": anchors,
            "subgraph": top_triples,
            "subgraph_text": subgraph_text,
        }

    @staticmethod
    def format_subgraph(
        anchors: list[tuple[str, float]],
        triples: list[dict],
    ) -> str:
        """Render the image-grounded subgraph as a human-readable block."""
        lines = ["=== Anatomies most visually similar to this image ==="]
        for i, (name, sim) in enumerate(anchors, 1):
            lines.append(f"{i}. {name}   (image similarity {sim:.3f})")
        lines.append("")
        lines.append("=== Clinical knowledge (from the knowledge graph) ===")
        if not triples:
            lines.append("- (no relevant triples found)")
        else:
            lines.append(KGRetriever.format_triples_for_prompt(triples))
        return "\n".join(lines)


# --------------------------------------------------------------------------
#  Inference method (drop-in alongside KGInference)
# --------------------------------------------------------------------------

class KGImageGroundedInference(BaseMethod):
    """Baseline 4C: Image-Grounded KG Inference.

    Single VLM pass. Retrieval anchored on the test image directly via
    MedSigLIP image↔anatomy similarity, then graph walk from anchor
    anatomies. No draft, no second VLM pass.
    """

    SYSTEM_PROMPT = (
        "You are an expert ENT (Ear, Nose, and Throat) physician. "
        "Provide detailed clinical descriptions of endoscopic images."
    )

    def __init__(
        self,
        model: BaseModelInference,
        retriever: KGImageGroundedRetriever,
        n_anchors: int = 3,
        top_k: int = 15,
    ):
        self.model = model
        self.retriever = retriever
        self.n_anchors = n_anchors
        self.top_k = top_k

    def _build_prompt(self, dp: DataPoint, image) -> str:
        result = self.retriever.retrieve(
            image,
            organ=dp.organ,
            n_anchors=self.n_anchors,
            top_k=self.top_k,
        )
        return PromptTemplates.format_kg_image_grounded(
            organ=dp.organ,
            classification=dp.classification,
            subgraph_block=result["subgraph_text"],
        )

    def inference(self, dp: DataPoint) -> str:
        image = dp.load_image()
        prompt = self._build_prompt(dp, image)
        return self.model(image, prompt, system_prompt=self.SYSTEM_PROMPT)

    def batch_inference(self, dps: list[DataPoint]) -> list[str]:
        images = [dp.load_image() for dp in dps]
        prompts = [self._build_prompt(dp, img) for dp, img in zip(dps, images)]
        return self.model.batch_call(images, prompts, system_prompt=self.SYSTEM_PROMPT)
