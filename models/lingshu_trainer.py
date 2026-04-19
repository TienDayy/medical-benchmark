"""
Lingshu-7B LoRA fine-tuning using HuggingFace Trainer.

Lingshu is a Qwen2.5-VL-7B medical VLM. Uses the Qwen2.5-VL chat template
and `qwen_vl_utils.process_vision_info` for image formatting.

Training targets the LLM-backbone linear layers; vision encoder and projector
are frozen (typical for VLM LoRA fine-tuning).
"""

import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    Trainer,
    TrainingArguments,
)
from torch.utils.data import Dataset as TorchDataset

from data_loader.dataset import DataPoint
from models.base_trainer import BaseModelTrainer
from prompts.prompt_templates import PromptTemplates
from utils.logger import setup_logger

logger = setup_logger(__name__)


def _find_all_linear_names(model) -> list[str]:
    """Return names of all nn.Linear layers in the LLM backbone.

    Skips vision encoder / projector / embed / lm_head so LoRA applies
    only to the language model.
    """
    skip = ["vision", "visual", "merger", "patch_embed", "embed_tokens", "lm_head"]
    names = set()
    for name, module in model.named_modules():
        if any(s in name.lower() for s in skip):
            continue
        if isinstance(module, torch.nn.Linear):
            parts = name.split(".")
            names.add(parts[-1])  # bare layer name (q_proj, k_proj, etc.)
    return list(names)


class _LingshuDataset(TorchDataset):
    """Wraps a list of DataPoints + processor for Lingshu LoRA training.

    Each item returns a dict with input_ids, attention_mask, pixel_values (or
    image_grid_thw), and labels (prompt masked to -100).
    """

    def __init__(
        self,
        data_points: list[DataPoint],
        processor,
        max_length: int = 1024,
        rag_contexts: dict = None,
    ):
        self.data_points = data_points
        self.processor = processor
        self.max_length = max_length
        self.rag_contexts = rag_contexts

    def __len__(self):
        return len(self.data_points)

    def _build_prompt(self, dp: DataPoint) -> str:
        if self.rag_contexts and dp.image_path in self.rag_contexts:
            return PromptTemplates.format_rag_retrieval(
                organ=dp.organ,
                classification=dp.classification,
                retrieved_descriptions=self.rag_contexts[dp.image_path],
            )
        return PromptTemplates.format_finetune_lora(
            organ=dp.organ,
            classification=dp.classification,
        )

    def __getitem__(self, idx):
        from qwen_vl_utils import process_vision_info

        dp = self.data_points[idx]
        image = dp.load_image()
        prompt = self._build_prompt(dp)
        answer = dp.description_en

        full_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": answer}],
            },
        ]
        prompt_only_messages = [full_messages[0]]

        full_text = self.processor.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False,
        )
        prompt_text = self.processor.apply_chat_template(
            prompt_only_messages, tokenize=False, add_generation_prompt=True,
        )

        images_full, videos_full = process_vision_info(full_messages)

        inputs_full = self.processor(
            text=[full_text],
            images=images_full,
            videos=videos_full,
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt",
        )
        # Run the SAME processor (not text-only tokenizer) on the prompt
        # so image tokens get expanded identically → prompt_len matches
        # the prompt portion of `inputs_full["input_ids"]`.
        inputs_prompt = self.processor(
            text=[prompt_text],
            images=images_full,
            videos=videos_full,
            return_tensors="pt",
        )

        input_ids = inputs_full["input_ids"][0]
        attention_mask = inputs_full["attention_mask"][0]

        prompt_len = inputs_prompt["input_ids"].shape[1]
        labels = input_ids.clone()
        labels[:prompt_len] = -100
        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[input_ids == pad_id] = -100

        item = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        for k in ("pixel_values", "image_grid_thw"):
            if k in inputs_full:
                item[k] = inputs_full[k]
        return item


class _LingshuDataCollator:
    """Stacks per-sample dicts into a batched dict."""

    def __call__(self, batch: list[dict]) -> dict:
        out = {}
        # text fields (already padded to max_length in dataset)
        for k in ("input_ids", "attention_mask", "labels"):
            out[k] = torch.stack([b[k] for b in batch])
        # image fields — Qwen2.5-VL's processor returns per-sample tensors;
        # concat along dim 0 (flat image token list for the whole batch)
        if "pixel_values" in batch[0]:
            out["pixel_values"] = torch.cat([b["pixel_values"] for b in batch], dim=0)
        if "image_grid_thw" in batch[0]:
            out["image_grid_thw"] = torch.cat([b["image_grid_thw"] for b in batch], dim=0)
        return out


class LingshuTrainer(BaseModelTrainer):
    """LoRA fine-tuning for Lingshu-7B (Qwen2.5-VL based)."""

    def __init__(
        self,
        model_path: str = "lingshu-medical-mllm/Lingshu-7B",
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        num_epochs: int = 3,
        batch_size: int = 2,
        gradient_accumulation_steps: int = 8,
        # Defaults tuned from Qwen2.5-VL LoRA best-practice guides
        # (HF Cookbook, PMC radiology-caption paper). See research notes
        # in final_result.md §18.
        learning_rate: float = 5e-4,
        warmup_ratio: float = 0.03,
        max_grad_norm: float = 1.0,
        logging_steps: int = 10,
        eval_steps: int = 50,
        save_strategy: str = "epoch",
        # Qwen2.5-VL expands 1 image placeholder to ~729 tokens. Text
        # needs ~300 more → set to 2048 so prompt+image+answer all fit.
        max_length: int = 2048,
        report_to: str = "none",
        gradient_checkpointing: bool = True,
        attn_implementation: str = "sdpa",
    ):
        self.model_path = model_path
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.learning_rate = learning_rate
        self.warmup_ratio = warmup_ratio
        self.max_grad_norm = max_grad_norm
        self.logging_steps = logging_steps
        self.eval_steps = eval_steps
        self.save_strategy = save_strategy
        self.max_length = max_length
        self.report_to = report_to
        self.gradient_checkpointing = gradient_checkpointing
        self.attn_implementation = attn_implementation

    def _load_model_and_processor(self):
        logger.info(f"Loading Lingshu from {self.model_path} ...")
        try:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                attn_implementation=self.attn_implementation,
                device_map="auto",
            )
        except (ImportError, ValueError) as e:
            logger.warning(f"{self.attn_implementation} unavailable ({e}); falling back to sdpa.")
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                device_map="auto",
            )
        processor = AutoProcessor.from_pretrained(self.model_path)
        processor.tokenizer.padding_side = "right"
        model.config.use_cache = False
        model.enable_input_require_grads()
        return model, processor

    def train(
        self,
        train_data: list[DataPoint],
        val_data: list[DataPoint] = None,
        output_dir: str = "./lingshu_lora",
        rag_contexts: dict = None,
        kg_contexts: dict = None,     # not used — kept for signature compat
        kg_b_contexts: dict = None,   # not used — kept for signature compat
    ):
        if kg_contexts or kg_b_contexts:
            logger.warning("LingshuTrainer ignores KG contexts (not implemented)")

        model, processor = self._load_model_and_processor()

        # Apply LoRA to LLM linear layers
        target_modules = _find_all_linear_names(model)
        logger.info(f"LoRA target modules ({len(target_modules)}): {target_modules}")
        lora_config = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            target_modules=target_modules,
            lora_dropout=self.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

        if self.gradient_checkpointing:
            model.gradient_checkpointing_enable()

        # Datasets
        logger.info(f"Preparing training dataset ({len(train_data)} samples)...")
        train_ds = _LingshuDataset(train_data, processor, self.max_length, rag_contexts)
        eval_ds = None
        if val_data:
            logger.info(f"Preparing validation dataset ({len(val_data)} samples)...")
            eval_ds = _LingshuDataset(val_data, processor, self.max_length, rag_contexts)

        # Training args
        args = TrainingArguments(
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
            eval_strategy="epoch" if eval_ds else "no",
            load_best_model_at_end=True if eval_ds else False,
            metric_for_best_model="eval_loss" if eval_ds else None,
            greater_is_better=False if eval_ds else None,
            lr_scheduler_type="cosine",
            weight_decay=0.0,
            remove_unused_columns=False,
            report_to=self.report_to,
            dataloader_pin_memory=True,
            gradient_checkpointing=self.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            save_total_limit=2,
            label_names=["labels"],
        )

        trainer = Trainer(
            model=model,
            args=args,
            data_collator=_LingshuDataCollator(),
            train_dataset=train_ds,
            eval_dataset=eval_ds,
        )

        logger.info("Starting Lingshu LoRA fine-tuning ...")
        trainer.train()

        logger.info(f"Saving adapter to {output_dir}")
        model.save_pretrained(output_dir)
        processor.save_pretrained(output_dir)

        del model, trainer
        torch.cuda.empty_cache()
        logger.info("Lingshu LoRA training complete.")
