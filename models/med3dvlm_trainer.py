"""
Med3DVLM LoRA fine-tuning trainer for the medical benchmark.

Trains a Med3DVLM model (DCFormer vision encoder + Mixer projector + Qwen2.5
LLM) with LoRA adapters on the LLM backbone while keeping vision/projector
components trainable.

The trainer follows the same three-stage paradigm as the original Med3DVLM:
  1. (External) Contrastive CLIP pretraining  -> ``pretrained_ViT.bin``
  2. (External) Projector pretraining         -> ``mm_projector.bin``
  3. (This trainer) LoRA fine-tuning on downstream task

Requirements:
    - Med3DVLM repository accessible (see ``med3dvlm.py`` for path setup)
    - Pretrained vision model weights (``pretrain_vision_model``)
    - Pretrained projector weights (``pretrain_mm_mlp_adapter``)
    - Dependencies: peft, transformers, SimpleITK, monai

Usage:
    trainer = Med3DVLMTrainer(
        model_path="Qwen/Qwen2.5-7B-Instruct",
        pretrain_vision_model="./output/DCFormer_SigLIP/pretrained_ViT.bin",
        pretrain_mm_mlp_adapter="./output/Med3DVLM-pretrain/mm_projector.bin",
    )
    trainer.train(train_data, val_data, output_dir="./med3dvlm_lora")
"""

import os
import sys
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset
from transformers import AutoTokenizer, Trainer, TrainingArguments

from data_loader.dataset import DataPoint
from data_loader.ct_dataset import CTDataPoint
from models.base_trainer import BaseModelTrainer
from prompts.prompt_templates import PromptTemplates
from utils.logger import setup_logger

logger = setup_logger(__name__)


# ------------------------------------------------------------------ #
#  Med3DVLM repo import helper
# ------------------------------------------------------------------ #

_MED3DVLM_REGISTERED = False


def _ensure_med3dvlm_imports():
    """Import Med3DVLM model classes and return VLMQwenForCausalLM."""
    global _MED3DVLM_REGISTERED

    med3dvlm_path = os.environ.get(
        "MED3DVLM_PATH",
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "Med3DVLM",
        ),
    )
    if not os.path.isdir(med3dvlm_path):
        raise ImportError(
            f"Med3DVLM repository not found at {med3dvlm_path}. "
            "Set the MED3DVLM_PATH environment variable to the Med3DVLM repo root."
        )
    if med3dvlm_path not in sys.path:
        sys.path.insert(0, med3dvlm_path)

    from src.model.llm.qwen import VLMQwenForCausalLM  # noqa: F401

    _MED3DVLM_REGISTERED = True
    return VLMQwenForCausalLM


# ------------------------------------------------------------------ #
#  LoRA target discovery
# ------------------------------------------------------------------ #


def _find_all_linear_names(model) -> list[str]:
    """Return names of all ``nn.Linear`` layers in the LLM backbone.

    Vision tower, projector, embed_tokens, and lm_head are excluded so
    that LoRA is applied only to the language model.
    """
    ignore_keywords = ["vision_tower", "mm_projector", "embed_tokens", "lm_head"]
    names = set()
    for name, module in model.named_modules():
        if any(kw in name for kw in ignore_keywords):
            continue
        if isinstance(module, torch.nn.Linear):
            names.add(name)
    return list(names)


# ------------------------------------------------------------------ #
#  Dataset & collator
# ------------------------------------------------------------------ #


class _Med3DVLMDataset(TorchDataset):
    """Converts ENT ``DataPoint`` objects into Med3DVLM training samples.

    Each sample contains:
      - ``image``:  3D tensor ``(1, D, H, W)``
      - ``input_id``: tokenised ``<im_patch>*N + prompt + answer``
      - ``label``: same as ``input_id`` with prompt tokens masked to ``-100``
      - ``attention_mask``
    """

    def __init__(
        self,
        data_points: list[DataPoint],
        tokenizer,
        proj_out_num: int,
        max_length: int = 512,
        rag_contexts: dict[str, str] = None,
        kg_contexts: dict[str, str] = None,
        kg_b_contexts: dict = None,
    ):
        self.data_points = data_points
        self.tokenizer = tokenizer
        self.proj_out_num = proj_out_num
        self.max_length = max_length
        self.image_tokens = "<im_patch>" * proj_out_num
        self.rag_contexts = rag_contexts
        self.kg_contexts = kg_contexts
        self.kg_b_contexts = kg_b_contexts

    def __len__(self):
        return len(self.data_points)

    # -- image loading ------------------------------------------------

    @staticmethod
    def _load_image(path: str) -> torch.Tensor:
        """Load an image file and return a float tensor ``(1, D, H, W)``."""
        if path.endswith((".nii", ".nii.gz")):
            import SimpleITK as sitk

            image = sitk.ReadImage(path)
            arr = sitk.GetArrayFromImage(image)
            arr = np.expand_dims(arr, axis=0)  # (1, D, H, W)
        else:
            # 2D image -> pseudo-3D (repeat along depth)
            from PIL import Image

            img = Image.open(path).convert("L").resize((256, 256))
            arr = np.array(img, dtype=np.float32) / 255.0
            arr = np.stack([arr] * 128, axis=0)  # (128, 256, 256)
            arr = np.expand_dims(arr, axis=0)  # (1, 128, 256, 256)
        return torch.from_numpy(arr).float()

    # -- prompt building (mirrors MedGemma trainer logic) -------------

    def _build_prompt(self, dp: DataPoint) -> str:
        """Build the text prompt, optionally augmented with RAG/KG context."""
        ip = dp.image_path
        rag = self.rag_contexts
        kg = self.kg_contexts
        kg_b = self.kg_b_contexts

        if kg_b and rag and ip in kg_b and ip in rag:
            ctx = kg_b[ip]
            return PromptTemplates.format_rag_kg_refine(
                organ=dp.organ,
                classification=dp.classification,
                draft=ctx["draft"],
                kg_context=ctx["kg_context"],
                retrieved_descriptions=rag[ip],
            )
        if kg_b and ip in kg_b:
            ctx = kg_b[ip]
            return PromptTemplates.format_knowledge_graph_refine(
                organ=dp.organ,
                classification=dp.classification,
                draft=ctx["draft"],
                kg_context=ctx["kg_context"],
            )
        if kg and rag and ip in kg and ip in rag:
            return PromptTemplates.format_rag_kg_combined(
                organ=dp.organ,
                classification=dp.classification,
                kg_context=kg[ip],
                retrieved_descriptions=rag[ip],
            )
        if kg and ip in kg:
            return PromptTemplates.format_knowledge_graph(
                organ=dp.organ,
                classification=dp.classification,
                kg_context=kg[ip],
            )
        if rag and ip in rag:
            return PromptTemplates.format_rag_retrieval(
                organ=dp.organ,
                classification=dp.classification,
                retrieved_descriptions=rag[ip],
            )
        return PromptTemplates.format_finetune_lora(
            organ=dp.organ,
            classification=dp.classification,
        )

    # -- __getitem__ --------------------------------------------------

    def __getitem__(self, idx):
        dp = self.data_points[idx]

        # Image
        image = self._load_image(dp.image_path)

        # Text
        prompt = self._build_prompt(dp)
        question = self.image_tokens + prompt
        answer = dp.description_en

        # Tokenise (question + answer)
        text_tensor = self.tokenizer(
            question + " " + answer,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        input_id = text_tensor["input_ids"][0]
        attention_mask = text_tensor["attention_mask"][0]

        # Ensure EOS at the end of valid tokens
        valid_len = torch.sum(attention_mask)
        if valid_len < len(input_id):
            input_id[valid_len] = self.tokenizer.eos_token_id

        # Build labels: mask the question part with -100
        question_tensor = self.tokenizer(
            question,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        question_len = torch.sum(question_tensor["attention_mask"][0])

        label = input_id.clone()
        label[:question_len] = -100
        if self.tokenizer.pad_token_id == self.tokenizer.eos_token_id:
            label[label == self.tokenizer.pad_token_id] = -100
            if valid_len < len(label):
                label[valid_len] = self.tokenizer.eos_token_id
        else:
            label[label == self.tokenizer.pad_token_id] = -100

        return {
            "image": image,
            "input_id": input_id,
            "label": label,
            "attention_mask": attention_mask,
        }


class _Med3DVLMDataCollator:
    """Collate a list of dataset samples into a batched dict.

    Converts singular keys (``image``, ``input_id``, ``label``) into the
    plural forms expected by ``VLMQwenForCausalLM.forward()``
    (``images``, ``input_ids``, ``labels``).
    """

    def __call__(self, batch: list[dict]) -> dict:
        images = torch.stack([b["image"] for b in batch])
        input_ids = torch.stack([b["input_id"] for b in batch])
        labels = torch.stack([b["label"] for b in batch])
        attention_mask = torch.stack([b["attention_mask"] for b in batch])

        return {
            "images": images,
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }


# ------------------------------------------------------------------ #
#  CT Dataset for fine-tuning on 3D NRRD volumes
# ------------------------------------------------------------------ #


class _CTMed3DVLMDataset(TorchDataset):
    """Converts CT ``CTDataPoint`` objects into Med3DVLM training samples.

    Each sample contains:
      - ``image``:  3D tensor ``(1, 128, 256, 256)`` (preprocessed)
      - ``input_id``: tokenised ``<im_patch>*N + prompt + answer``
      - ``label``: same as ``input_id`` with prompt tokens masked to ``-100``
      - ``attention_mask``
    """

    def __init__(
        self,
        data_points: list,
        tokenizer,
        proj_out_num: int,
        max_length: int = 512,
        rag_contexts: dict = None,
    ):
        self.data_points = data_points
        self.tokenizer = tokenizer
        self.proj_out_num = proj_out_num
        self.max_length = max_length
        self.image_tokens = "<im_patch>" * proj_out_num
        self.rag_contexts = rag_contexts

        import monai.transforms as mtf
        self.transform = mtf.Compose([
            mtf.CropForeground(allow_smaller=True),
            mtf.Resize(spatial_size=[128, 256, 256], mode="bilinear"),
            mtf.ToTensor(dtype=torch.float),
        ])

    def __len__(self):
        return len(self.data_points)

    def _load_nrrd(self, path: str) -> torch.Tensor:
        """Load NRRD, normalize to [0,1], crop+resize to (1, 128, 256, 256)."""
        import SimpleITK as sitk

        image = sitk.ReadImage(path)
        arr = sitk.GetArrayFromImage(image).astype(np.float32)
        arr = np.expand_dims(arr, axis=0)  # (1, D, H, W)
        arr = arr - arr.min()
        arr = arr / np.clip(arr.max(), a_min=1e-8, a_max=None)
        return self.transform(arr)  # (1, 128, 256, 256)

    def __getitem__(self, idx):
        dp = self.data_points[idx]

        # Image
        image = self._load_nrrd(dp.image_path)

        # Text: use RAG prompt if available, else direct prompt
        if self.rag_contexts and dp.image_id in self.rag_contexts:
            prompt = PromptTemplates.CT_RAG_CONCLUSION.format(
                retrieved_conclusions=self.rag_contexts[dp.image_id],
            )
        else:
            prompt = PromptTemplates.CT_DIRECT_CONCLUSION
        question = self.image_tokens + prompt
        answer = dp.conclusion

        # Tokenise (question + answer)
        text_tensor = self.tokenizer(
            question + " " + answer,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        input_id = text_tensor["input_ids"][0]
        attention_mask = text_tensor["attention_mask"][0]

        # Ensure EOS at the end of valid tokens
        valid_len = torch.sum(attention_mask)
        if valid_len < len(input_id):
            input_id[valid_len] = self.tokenizer.eos_token_id

        # Build labels: mask the question part with -100
        question_tensor = self.tokenizer(
            question,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        question_len = torch.sum(question_tensor["attention_mask"][0])

        label = input_id.clone()
        label[:question_len] = -100
        if self.tokenizer.pad_token_id == self.tokenizer.eos_token_id:
            label[label == self.tokenizer.pad_token_id] = -100
            if valid_len < len(label):
                label[valid_len] = self.tokenizer.eos_token_id
        else:
            label[label == self.tokenizer.pad_token_id] = -100

        return {
            "image": image,
            "input_id": input_id,
            "label": label,
            "attention_mask": attention_mask,
        }


# ------------------------------------------------------------------ #
#  Model-args dataclass (mirrors Med3DVLM train_vlm.py ModelArguments)
# ------------------------------------------------------------------ #


@dataclass
class _VisionModelArgs:
    """Minimal model arguments needed by ``initialize_vision_modules``."""

    input_size: tuple = (256, 256, 128)
    patch_size: tuple = (16, 16, 16)
    dim: int = 768
    depth: int = 12

    vision_tower: str = "dcformer"
    vision_select_layer: int = -2
    vision_select_feature: str = "cls_patch"
    freeze_vision_tower: bool = False

    mm_projector_type: str = "mixer"
    mm_mlp_depth: int = 2
    proj_out_num: int = 256

    low_output_size: List[int] = field(default_factory=lambda: [192, 128])
    high_output_size: List[int] = field(default_factory=lambda: [64, 128])

    pretrain_vision_model: Optional[str] = None
    pretrain_clip_model: Optional[str] = None
    pretrain_mm_mlp_adapter: Optional[str] = None
    tune_mm_mlp_adapter: bool = False
    num_new_tokens: int = 1


# ------------------------------------------------------------------ #
#  Trainer
# ------------------------------------------------------------------ #


class Med3DVLMTrainer(BaseModelTrainer):
    """LoRA fine-tuning trainer for Med3DVLM.

    Initialises the full Med3DVLM architecture (Qwen + DCFormer + Mixer),
    loads pretrained vision and projector weights, applies LoRA to the LLM
    backbone, and trains on ``DataPoint`` objects from the benchmark dataset.

    After training the output directory contains:
      - ``model_with_lora.bin`` — full state dict (base + LoRA), compatible
        with the Med3DVLM ``merge_lora_weights_and_save_hf_model.py`` script.
      - Model config and tokenizer for convenience.
    """

    def __init__(
        self,
        model_path: str = "Qwen/Qwen2.5-7B-Instruct",
        pretrain_vision_model: str = None,
        pretrain_mm_mlp_adapter: str = None,
        vision_tower: str = "dcformer",
        mm_projector_type: str = "mixer",
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        num_epochs: int = 5,
        batch_size: int = 8,
        gradient_accumulation_steps: int = 1,
        learning_rate: float = 5e-5,
        warmup_ratio: float = 0.03,
        max_grad_norm: float = 1.0,
        model_max_length: int = 512,
        logging_steps: int = 10,
        eval_steps: int = 100,
        save_strategy: str = "epoch",
        report_to: str = "tensorboard",
        gradient_checkpointing: bool = False,
    ):
        self.model_path = model_path
        self.pretrain_vision_model = pretrain_vision_model
        self.pretrain_mm_mlp_adapter = pretrain_mm_mlp_adapter
        self.vision_tower = vision_tower
        self.mm_projector_type = mm_projector_type
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.learning_rate = learning_rate
        self.warmup_ratio = warmup_ratio
        self.max_grad_norm = max_grad_norm
        self.model_max_length = model_max_length
        self.logging_steps = logging_steps
        self.eval_steps = eval_steps
        self.save_strategy = save_strategy
        self.weight_decay = 0.0
        self.report_to = report_to
        self.gradient_checkpointing = gradient_checkpointing

    # ------------------------------------------------------------------

    def _load_model_and_tokenizer(self):
        """Build the full Med3DVLM model with LoRA and return (model, tokenizer, proj_out_num)."""
        VLMQwenForCausalLM = _ensure_med3dvlm_imports()

        # --- Tokenizer ---
        logger.info(f"Loading tokenizer from {self.model_path} ...")
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            model_max_length=self.model_max_length,
            padding_side="right",
            use_fast=False,
        )
        special_token = {"additional_special_tokens": ["<im_patch>"]}
        tokenizer.add_special_tokens(special_token)
        if tokenizer.unk_token is not None and tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.unk_token

        # --- Base LLM ---
        logger.info(f"Loading base model from {self.model_path} ...")
        model = VLMQwenForCausalLM.from_pretrained(self.model_path)
        model.config.use_cache = False

        # --- Vision modules ---
        model_args = _VisionModelArgs(
            vision_tower=self.vision_tower,
            mm_projector_type=self.mm_projector_type,
            pretrain_vision_model=self.pretrain_vision_model,
            pretrain_mm_mlp_adapter=self.pretrain_mm_mlp_adapter,
        )

        # Determine proj_out_num from projector type
        if self.mm_projector_type == "low_high_mlp":
            model_args.proj_out_num = 288
        elif self.mm_projector_type in ("mlp", "mhsa"):
            model_args.proj_out_num = 32
        else:
            model_args.proj_out_num = 256

        logger.info("Initializing vision modules ...")
        model.get_model().initialize_vision_modules(model_args=model_args)
        model.initialize_vision_tokenizer(model_args, tokenizer)

        model.enable_input_require_grads()
        if self.gradient_checkpointing:
            model.gradient_checkpointing_enable()

        # --- LoRA ---
        from peft import LoraConfig, get_peft_model

        lora_config = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            target_modules=_find_all_linear_names(model),
            lora_dropout=self.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        logger.info("Applying LoRA adapters to LLM backbone ...")
        model = get_peft_model(model, lora_config)

        # Unfreeze vision tower, projector, and embedding layers
        for name, param in model.named_parameters():
            if any(
                kw in name
                for kw in ["vision_tower", "mm_projector", "embed_tokens", "lm_head"]
            ):
                param.requires_grad = True

        model.print_trainable_parameters()

        proj_out_num = model.get_model().mm_projector.proj_out_num
        return model, tokenizer, proj_out_num

    # ------------------------------------------------------------------

    def train(
        self,
        train_data: list[DataPoint],
        val_data: list[DataPoint] = None,
        output_dir: str = "./med3dvlm_lora_adapter",
        rag_contexts: dict[str, str] = None,
        kg_contexts: dict[str, str] = None,
        kg_b_contexts: dict = None,
    ):
        """Fine-tune Med3DVLM with LoRA on the provided data.

        Args:
            train_data: Training ``DataPoint`` objects.
            val_data: Optional validation ``DataPoint`` objects.
            output_dir: Where to save the trained model state.
            rag_contexts: Optional image_path -> retrieved descriptions.
            kg_contexts: Optional image_path -> KG triples (Pattern A).
            kg_b_contexts: Optional image_path -> {draft, kg_context} (Pattern B).
        """
        model, tokenizer, proj_out_num = self._load_model_and_tokenizer()

        # --- Datasets ---
        logger.info(f"Preparing training dataset ({len(train_data)} samples) ...")
        train_dataset = _Med3DVLMDataset(
            train_data,
            tokenizer,
            proj_out_num,
            self.model_max_length,
            rag_contexts=rag_contexts,
            kg_contexts=kg_contexts,
            kg_b_contexts=kg_b_contexts,
        )

        eval_dataset = None
        if val_data:
            logger.info(f"Preparing validation dataset ({len(val_data)} samples) ...")
            eval_dataset = _Med3DVLMDataset(
                val_data,
                tokenizer,
                proj_out_num,
                self.model_max_length,
                rag_contexts=rag_contexts,
                kg_contexts=kg_contexts,
                kg_b_contexts=kg_b_contexts,
            )

        data_collator = _Med3DVLMDataCollator()

        # --- Training arguments ---
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.num_epochs,
            per_device_train_batch_size=self.batch_size,
            per_device_eval_batch_size=self.batch_size,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            learning_rate=self.learning_rate,
            warmup_ratio=self.warmup_ratio,
            max_grad_norm=self.max_grad_norm,
            bf16=True,
            logging_steps=self.logging_steps,
            save_strategy=self.save_strategy,
            eval_strategy="steps" if eval_dataset else "no",
            eval_steps=self.eval_steps if eval_dataset else None,
            lr_scheduler_type="cosine",
            weight_decay=0.0,
            remove_unused_columns=False,
            report_to=self.report_to,
            dataloader_pin_memory=True,
            gradient_checkpointing=self.gradient_checkpointing,
        )

        # --- Trainer ---
        trainer = Trainer(
            model=model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
        )

        # --- Train ---
        logger.info("Starting Med3DVLM LoRA fine-tuning ...")
        trainer.train()
        trainer.save_state()

        # --- Save ---
        os.makedirs(output_dir, exist_ok=True)

        # Save full state dict (compatible with Med3DVLM merge script)
        logger.info(f"Saving model_with_lora.bin to {output_dir}")
        state_dict = model.state_dict()
        torch.save(state_dict, os.path.join(output_dir, "model_with_lora.bin"))

        # Save config & tokenizer for convenience
        model.get_model().config.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)

        logger.info(
            f"Training complete. To create a merged HuggingFace model, run:\n"
            f"  python Med3DVLM/src/utils/merge_lora_weights_and_save_hf_model.py \\\n"
            f"    --model_with_lora {os.path.join(output_dir, 'model_with_lora.bin')} \\\n"
            f"    --output_dir ./models/Med3DVLM-merged"
        )

        # Cleanup
        del model, trainer
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    #  CT fine-tuning from a merged Med3DVLM model
    # ------------------------------------------------------------------

    def _load_merged_model_and_tokenizer(self, merged_model_path: str):
        """Load an already-merged Med3DVLM model and apply LoRA.

        Use this instead of ``_load_model_and_tokenizer`` when you have
        a fully merged Med3DVLM checkpoint (e.g. ``Med3DVLM-Qwen-2.5-7B``).
        """
        _ensure_med3dvlm_imports()
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model

        logger.info(f"Loading merged Med3DVLM tokenizer from {merged_model_path} ...")
        tokenizer = AutoTokenizer.from_pretrained(
            merged_model_path,
            model_max_length=self.model_max_length,
            padding_side="right",
            use_fast=False,
            trust_remote_code=True,
        )

        logger.info(f"Loading merged Med3DVLM model from {merged_model_path} ...")
        model = AutoModelForCausalLM.from_pretrained(
            merged_model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        model.config.use_cache = False
        model.enable_input_require_grads()

        proj_out_num = getattr(model.get_model().config, "proj_out_num", 256)

        # Apply LoRA only to LLM backbone
        lora_config = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            target_modules=_find_all_linear_names(model),
            lora_dropout=self.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        logger.info("Applying LoRA adapters to LLM backbone ...")
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

        return model, tokenizer, proj_out_num

    def train_ct(
        self,
        train_data: list,
        val_data: list = None,
        merged_model_path: str = None,
        output_dir: str = "./ct_lora_adapter",
        rag_contexts: dict = None,
    ):
        """Fine-tune merged Med3DVLM with LoRA on CT data.

        Args:
            train_data: Training ``CTDataPoint`` objects.
            val_data: Optional validation ``CTDataPoint`` objects.
            merged_model_path: Path to merged Med3DVLM checkpoint.
            output_dir: Where to save the trained adapter.
        """
        model, tokenizer, proj_out_num = self._load_merged_model_and_tokenizer(
            merged_model_path
        )

        # --- Datasets ---
        logger.info(f"Preparing CT training dataset ({len(train_data)} samples) ...")
        train_dataset = _CTMed3DVLMDataset(
            train_data, tokenizer, proj_out_num, self.model_max_length,
            rag_contexts=rag_contexts,
        )

        eval_dataset = None
        if val_data:
            logger.info(f"Preparing CT validation dataset ({len(val_data)} samples) ...")
            eval_dataset = _CTMed3DVLMDataset(
                val_data, tokenizer, proj_out_num, self.model_max_length,
                rag_contexts=rag_contexts,
            )

        data_collator = _Med3DVLMDataCollator()

        # --- Training arguments ---
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.num_epochs,
            per_device_train_batch_size=self.batch_size,
            per_device_eval_batch_size=self.batch_size,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            learning_rate=self.learning_rate,
            warmup_ratio=self.warmup_ratio,
            max_grad_norm=self.max_grad_norm,
            bf16=True,
            logging_steps=self.logging_steps,
            save_strategy="epoch",
            eval_strategy="epoch" if eval_dataset else "no",
            load_best_model_at_end=True if eval_dataset else False,
            metric_for_best_model="eval_loss" if eval_dataset else None,
            greater_is_better=False if eval_dataset else None,
            lr_scheduler_type="cosine",
            weight_decay=self.weight_decay if hasattr(self, "weight_decay") else 0.01,
            remove_unused_columns=False,
            report_to=self.report_to,
            dataloader_pin_memory=True,
            gradient_checkpointing=self.gradient_checkpointing,
            save_total_limit=2,
        )

        # --- Trainer ---
        trainer = Trainer(
            model=model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
        )

        # --- Train ---
        logger.info("Starting CT Med3DVLM LoRA fine-tuning ...")
        trainer.train()
        trainer.save_state()

        # --- Save adapter ---
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Saving LoRA adapter to {output_dir}")
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)

        logger.info(f"CT LoRA fine-tuning complete. Adapter saved to {output_dir}")

        del model, trainer
        torch.cuda.empty_cache()
