"""
MedGemma 1.5 (4B) multimodal inference wrapper.

Based on `google/medgemma-1.5-4b-it` (image-text-to-text). Follows the
official pattern from the model card exactly: direct `model.generate()` +
`processor.apply_chat_template(..., tokenize=True, return_dict=True,
return_tensors="pt")`, NOT the HF `pipeline` API.

Why a separate file from medgemma.py: the `pipeline("image-text-to-text")`
path used for MedGemma 4B-IT emits the wrong stop token on 1.5 and the
model falls into degenerate repetition loops (e.g. "mucosa retraction\\n"
repeating until max_new_tokens). Using model.generate + the processor's
native chat template respects the Gemma 3 turn-end token and produces
well-formed, concise outputs.

Usage:
    model = MedGemma15Inference(model_path="google/medgemma-1.5-4b-it")
    out = model(pil_image, "Describe the findings.", system_prompt=None)
"""

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import PeftModel

from models.base_model import BaseModelInference
from utils.logger import setup_logger

logger = setup_logger(__name__)


class MedGemma15Inference(BaseModelInference):
    """
    Model wrapper for MedGemma 1.5 (4B instruction-tuned).
    Supports base model and optional LoRA adapter.
    """

    def __init__(
        self,
        model_path: str = "google/medgemma-1.5-4b-it",
        adapter_path: str = None,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        max_new_tokens: int = 512,
        batch_size: int = 1,
    ):
        self.device = device
        self.torch_dtype = torch_dtype
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size

        logger.info(f"Loading MedGemma 1.5 base model from {model_path} ...")
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            device_map="auto",
        )

        if adapter_path:
            logger.info(f"Loading LoRA adapter from {adapter_path} ...")
            model = PeftModel.from_pretrained(model, adapter_path)
            model = model.merge_and_unload()

        self.model = model
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(model_path)
        # Pad on left for batch decoding
        self.processor.tokenizer.padding_side = "left"
        if self.processor.tokenizer.pad_token_id is None:
            self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id

        # Deterministic generation by default (do_sample=False as per model card)
        self.model.generation_config.do_sample = False
        self.model.generation_config.pad_token_id = self.processor.tokenizer.pad_token_id

        logger.info("MedGemma 1.5 model loaded successfully.")

    # ------------------------------------------------------------------
    # Message building — Gemma 3 chat template, image before text
    # ------------------------------------------------------------------

    def _build_messages(
        self, image: Image.Image, prompt: str, system_prompt: str = None,
    ) -> list:
        messages = []
        if system_prompt:
            messages.append({
                "role": "system",
                "content": [{"type": "text", "text": system_prompt}],
            })
        messages.append({
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        })
        return messages

    def _prepare_inputs(self, messages_list: list) -> dict:
        """Convert a list of message-dicts (one per sample) into model inputs."""
        inputs = self.processor.apply_chat_template(
            messages_list,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        )
        return inputs.to(self.model.device, dtype=self.torch_dtype)

    # ------------------------------------------------------------------
    # BaseModelInference interface
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def __call__(
        self, image: Image.Image, prompt: str, system_prompt: str = None,
    ) -> str:
        messages = self._build_messages(image, prompt, system_prompt)
        inputs = self._prepare_inputs([messages])
        input_len = inputs["input_ids"].shape[-1]

        generation = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )
        # Trim the prompt portion
        trimmed = generation[0][input_len:]
        decoded = self.processor.decode(trimmed, skip_special_tokens=True)
        return decoded.strip()

    @torch.inference_mode()
    def batch_call(
        self,
        images: list,
        prompts: list,
        system_prompt: str = None,
    ) -> list:
        messages_list = [
            self._build_messages(img, p, system_prompt)
            for img, p in zip(images, prompts)
        ]
        inputs = self._prepare_inputs(messages_list)
        input_len = inputs["input_ids"].shape[-1]

        generation = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )
        # Trim prompt portion per sample (left-padded so all inputs share length)
        trimmed = generation[:, input_len:]
        decoded = self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return [d.strip() for d in decoded]
