"""
MedGemma QLoRA fine-tuning using TRL SFTTrainer.
Reference: google-health/medgemma fine_tune_with_hugging_face.ipynb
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


class MedGemmaTrainer(BaseModelTrainer):
    """
    Fine-tunes MedGemma with QLoRA (4-bit quantization + LoRA adapters)
    using the TRL SFTTrainer.
    """

    def __init__(
        self,
        model_path: str = "google/medgemma-4b-it",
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
        """Load MedGemma with 4-bit quantization."""
        logger.info(f"Loading MedGemma from {self.model_path} with 4-bit quantization...")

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
        # Right padding for training (as per MedGemma notebook)
        processor.tokenizer.padding_side = "right"

        logger.info("Model and processor loaded.")
        return model, processor

    def _get_peft_config(self) -> LoraConfig:
        """Create LoRA configuration following MedGemma notebook."""
        return LoraConfig(
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            r=self.lora_r,
            bias="none",
            target_modules="all-linear",
            task_type="CAUSAL_LM",
            modules_to_save=["lm_head", "embed_tokens"],
        )

    def _datapoints_to_hf_dataset(
        self,
        data_points: list[DataPoint],
        rag_contexts: dict[str, str] = None,
        kg_contexts: dict[str, str] = None,
        kg_b_contexts: dict = None,
    ) -> Dataset:
        """Convert DataPoints to a HuggingFace Dataset with 'image' and 'messages' columns.

        Args:
            data_points: List of training DataPoints.
            rag_contexts: Optional dict mapping image_path -> formatted retrieved descriptions.
            kg_contexts: Optional dict mapping image_path -> formatted KG triples (Pattern A).
            kg_b_contexts: Optional dict mapping image_path -> {"draft": str, "kg_context": str} (Pattern B).
        """
        records = []
        for dp in data_points:
            if kg_b_contexts and rag_contexts and dp.image_path in kg_b_contexts and dp.image_path in rag_contexts:
                ctx = kg_b_contexts[dp.image_path]
                prompt = PromptTemplates.format_rag_kg_refine(
                    organ=dp.organ,
                    classification=dp.classification,
                    draft=ctx["draft"],
                    kg_context=ctx["kg_context"],
                    retrieved_descriptions=rag_contexts[dp.image_path],
                )
            elif kg_b_contexts and dp.image_path in kg_b_contexts:
                ctx = kg_b_contexts[dp.image_path]
                prompt = PromptTemplates.format_knowledge_graph_refine(
                    organ=dp.organ,
                    classification=dp.classification,
                    draft=ctx["draft"],
                    kg_context=ctx["kg_context"],
                )
            elif kg_contexts and rag_contexts and dp.image_path in kg_contexts and dp.image_path in rag_contexts:
                prompt = PromptTemplates.format_rag_kg_combined(
                    organ=dp.organ,
                    classification=dp.classification,
                    kg_context=kg_contexts[dp.image_path],
                    retrieved_descriptions=rag_contexts[dp.image_path],
                )
            elif kg_contexts and dp.image_path in kg_contexts:
                prompt = PromptTemplates.format_knowledge_graph(
                    organ=dp.organ,
                    classification=dp.classification,
                    kg_context=kg_contexts[dp.image_path],
                )
            elif rag_contexts and dp.image_path in rag_contexts:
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
        """Create the data collator following MedGemma notebook."""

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

            # Labels = input_ids with padding/image tokens masked
            labels = batch["input_ids"].clone()

            image_token_id = processor.tokenizer.convert_tokens_to_ids(
                processor.tokenizer.special_tokens_map["boi_token"]
            )
            labels[labels == processor.tokenizer.pad_token_id] = -100
            labels[labels == image_token_id] = -100
            labels[labels == 262144] = -100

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
        """
        Fine-tune MedGemma with QLoRA on ENT training data.

        Args:
            train_data: List of training DataPoints.
            val_data: Optional validation DataPoints (a subset is used for eval).
            output_dir: Directory to save the trained LoRA adapter.
            rag_contexts: Optional dict mapping image_path -> formatted retrieved
                          descriptions. When provided, training uses the RAG prompt.
            kg_contexts: Optional dict mapping image_path -> formatted KG triples (Pattern A).
            kg_b_contexts: Optional dict mapping image_path -> {"draft", "kg_context"} (Pattern B).
        """
        # Load model
        model, processor = self._load_model_and_processor()
        peft_config = self._get_peft_config()
        collate_fn = self._make_collate_fn(processor)

        # Convert to HF datasets
        logger.info(f"Preparing training dataset ({len(train_data)} samples)...")
        train_dataset = self._datapoints_to_hf_dataset(train_data, rag_contexts, kg_contexts, kg_b_contexts)

        eval_dataset = None
        if val_data:
            logger.info(f"Preparing validation dataset ({len(val_data)} samples)...")
            val_dataset = self._datapoints_to_hf_dataset(val_data, rag_contexts, kg_contexts, kg_b_contexts)
            # Use a subset for faster evaluation
            subset_size = min(self.val_subset_size, len(val_dataset))
            eval_dataset = val_dataset.shuffle(seed=42).select(range(subset_size))

        # Training config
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

        # Build trainer
        trainer = SFTTrainer(
            model=model,
            args=sft_config,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            peft_config=peft_config,
            processing_class=processor,
            data_collator=collate_fn,
        )

        # Train
        logger.info("Starting QLoRA fine-tuning...")
        trainer.train()

        # Save adapter
        logger.info(f"Saving adapter to {output_dir}")
        trainer.save_model(output_dir)

        # Cleanup
        del model
        del trainer
        torch.cuda.empty_cache()
        logger.info("Training complete.")
