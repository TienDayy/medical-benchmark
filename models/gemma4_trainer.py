"""
Gemma 4 (E2B / E4B) QLoRA fine-tuning using TRL SFTTrainer.

Same multimodal recipe as `MedGemmaTrainer` (image-text-to-text, 4-bit
QLoRA, LoRA on all-linear + lm_head/embed_tokens), with two Gemma-4
specifics:

1. `ensure_weight_tying=True` in `LoraConfig` — Gemma 4 ties
   `lm_head` and `embed_tokens`; peft needs this flag to keep them tied
   after wrapping.
2. Labels mask `boi_token`, `eoi_token`, and `image_token` ids (not just
   `boi_token` + pad, as MedGemma does) — Gemma 4 uses three distinct
   image markers during processing.

The default recipe matches §11 of final_result.md so Gemma 4 results are
directly comparable to MedGemma-4B-IT and MedGemma-1.5.
"""

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from data_loader.dataset import DataPoint
from models.base_trainer import BaseModelTrainer
from prompts.prompt_templates import PromptTemplates
from utils.logger import setup_logger

logger = setup_logger(__name__)


class Gemma4Trainer(BaseModelTrainer):
    """QLoRA fine-tuner for Gemma 4 (E2B / E4B instruction-tuned)."""

    def __init__(
        self,
        model_path: str = "google/gemma-4-E4B-it",
        lora_r: int = 16,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        num_epochs: int = 3,
        batch_size: int = 4,
        gradient_accumulation_steps: int = 4,
        learning_rate: float = 2e-4,
        warmup_ratio: float = 0.03,
        max_grad_norm: float = 0.3,
        logging_steps: int = 10,
        eval_steps: int = 50,
        save_strategy: str = "epoch",
        val_subset_size: int = 200,
        report_to: str = "tensorboard",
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
        self.val_subset_size = val_subset_size
        self.report_to = report_to

    def _load_model_and_processor(self):
        logger.info(f"Loading Gemma 4 from {self.model_path} with 4-bit quantization...")

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_storage=torch.bfloat16,
        )

        model = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            quantization_config=quantization_config,
            attn_implementation="eager",
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

        processor = AutoProcessor.from_pretrained(self.model_path)
        processor.tokenizer.padding_side = "right"

        logger.info("Model and processor loaded.")
        return model, processor

    def _get_peft_config(self) -> LoraConfig:
        return LoraConfig(
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            r=self.lora_r,
            bias="none",
            target_modules="all-linear",
            task_type="CAUSAL_LM",
            modules_to_save=["lm_head", "embed_tokens"],
            ensure_weight_tying=True,
        )

    def _datapoints_to_hf_dataset(
        self,
        data_points: list[DataPoint],
        rag_contexts: dict[str, str] = None,
        kg_contexts: dict[str, str] = None,
        kg_b_contexts: dict = None,
    ) -> Dataset:
        records = []
        for dp in data_points:
            if rag_contexts and dp.image_path in rag_contexts:
                prompt = PromptTemplates.format_rag_retrieval(
                    organ=dp.organ,
                    classification=dp.classification,
                    retrieved_descriptions=rag_contexts[dp.image_path],
                )
            else:
                prompt = PromptTemplates.format_finetune_lora(
                    organ=dp.organ,
                    classification=dp.classification,
                )
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": dp.description_en},
                    ],
                },
            ]
            records.append({
                "image": dp.load_image(),
                "messages": messages,
            })

        return Dataset.from_list(records)

    def _make_collate_fn(self, processor: AutoProcessor):
        tk = processor.tokenizer
        pad_id = tk.pad_token_id

        # Gemma 4 has three distinct image-marker tokens. Mask all of them so
        # the LM-loss is computed only over true text tokens.
        image_marker_ids = set()
        for key in ("boi_token", "eoi_token", "image_token"):
            tok = tk.special_tokens_map.get(key)
            if tok is None:
                continue
            tid = tk.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0:
                image_marker_ids.add(tid)

        def collate_fn(examples: list[dict]):
            texts = []
            images = []
            for example in examples:
                images.append([example["image"].convert("RGB")])
                texts.append(
                    processor.apply_chat_template(
                        example["messages"],
                        add_generation_prompt=False,
                        tokenize=False,
                    ).strip()
                )

            batch = processor(
                text=texts, images=images, return_tensors="pt", padding=True
            )

            labels = batch["input_ids"].clone()
            labels[labels == pad_id] = -100
            for tid in image_marker_ids:
                labels[labels == tid] = -100
            batch["labels"] = labels
            return batch

        return collate_fn

    def train(
        self,
        train_data: list[DataPoint],
        val_data: list[DataPoint] = None,
        output_dir: str = "./lora_adapter",
        rag_contexts: dict[str, str] = None,
        kg_contexts: dict[str, str] = None,
        kg_b_contexts: dict = None,
    ):
        model, processor = self._load_model_and_processor()
        peft_config = self._get_peft_config()
        collate_fn = self._make_collate_fn(processor)

        logger.info(f"Preparing training dataset ({len(train_data)} samples)...")
        train_dataset = self._datapoints_to_hf_dataset(
            train_data, rag_contexts, kg_contexts, kg_b_contexts,
        )

        eval_dataset = None
        if val_data:
            logger.info(f"Preparing validation dataset ({len(val_data)} samples)...")
            val_dataset = self._datapoints_to_hf_dataset(
                val_data, rag_contexts, kg_contexts, kg_b_contexts,
            )
            subset_size = min(self.val_subset_size, len(val_dataset))
            eval_dataset = val_dataset.shuffle(seed=42).select(range(subset_size))

        sft_config = SFTConfig(
            output_dir=output_dir,
            num_train_epochs=self.num_epochs,
            per_device_train_batch_size=self.batch_size,
            per_device_eval_batch_size=self.batch_size,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            gradient_checkpointing=True,
            optim="adamw_torch_fused",
            logging_steps=self.logging_steps,
            save_strategy=self.save_strategy,
            eval_strategy="steps" if eval_dataset else "no",
            eval_steps=self.eval_steps if eval_dataset else None,
            learning_rate=self.learning_rate,
            bf16=True,
            max_grad_norm=self.max_grad_norm,
            warmup_ratio=self.warmup_ratio,
            lr_scheduler_type="linear",
            push_to_hub=False,
            report_to=self.report_to,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            dataset_kwargs={"skip_prepare_dataset": True},
            remove_unused_columns=False,
            label_names=["labels"],
        )

        trainer = SFTTrainer(
            model=model,
            args=sft_config,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            peft_config=peft_config,
            processing_class=processor,
            data_collator=collate_fn,
        )

        logger.info("Starting QLoRA fine-tuning...")
        trainer.train()

        logger.info(f"Saving adapter to {output_dir}")
        trainer.save_model(output_dir)

        del model
        del trainer
        torch.cuda.empty_cache()
        logger.info("Training complete.")
