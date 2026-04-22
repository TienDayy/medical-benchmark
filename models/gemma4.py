"""
Gemma 4 (E2B / E4B) multimodal inference wrapper.

Based on `google/gemma-4-E4B-it` (image-text-to-text). Used for 2D ENT
direct inference. Thinking mode is disabled by default for deterministic,
single-pass generation.

Usage:
    model = Gemma4Inference(model_path="google/gemma-4-E4B-it")
    out = model(pil_image, "Describe the findings.", system_prompt=None)
"""

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import PeftModel

from models.base_model import BaseModelInference
from utils.logger import setup_logger

logger = setup_logger(__name__)


class Gemma4Inference(BaseModelInference):
    """
    Model wrapper for Gemma 4 (E2B / E4B instruction-tuned variants).
    Supports base model and optional LoRA adapter.
    """

    def __init__(
        self,
        model_path: str = "google/gemma-4-E4B-it",
        adapter_path: str = None,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        max_new_tokens: int = 512,
        batch_size: int = 1,
        enable_thinking: bool = False,
    ):
        self.device = device
        self.torch_dtype = torch_dtype
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.enable_thinking = enable_thinking

        logger.info(f"Loading Gemma 4 base model from {model_path} ...")
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=torch_dtype,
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

        # Deterministic generation by default
        self.model.generation_config.do_sample = False
        self.model.generation_config.pad_token_id = self.processor.tokenizer.pad_token_id

        logger.info("Gemma 4 model loaded successfully.")

    # ------------------------------------------------------------------
    # Message building (Gemma 4 chat template)
    # Per docs_model.md: place image content BEFORE text for optimal
    # multimodal performance.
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
            enable_thinking=self.enable_thinking,
        )
        return inputs.to(self.model.device)

    def _decode_outputs(self, generated_ids, input_ids) -> list:
        trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(input_ids, generated_ids)
        ]
        raw_outputs = self.processor.batch_decode(
            trimmed,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        results = []
        for raw in raw_outputs:
            # Gemma 4 with thinking disabled on E4B emits the final answer
            # directly, but parse_response safely strips any residual
            # <|channel>thought\n<channel|> markers if present.
            parsed = None
            if hasattr(self.processor, "parse_response"):
                try:
                    parsed = self.processor.parse_response(raw)
                except Exception:
                    parsed = None
            if isinstance(parsed, dict):
                text = parsed.get("content") or parsed.get("text") or raw
            elif isinstance(parsed, str):
                text = parsed
            else:
                text = raw
            # Final cleanup: strip any special tokens that leaked through
            text = text.replace("<end_of_turn>", "").replace("<eos>", "")
            results.append(text.strip())
        return results

    # ------------------------------------------------------------------
    # BaseModelInference interface
    # ------------------------------------------------------------------

    @torch.no_grad()
    def __call__(
        self, image: Image.Image, prompt: str, system_prompt: str = None,
    ) -> str:
        messages = self._build_messages(image, prompt, system_prompt)
        inputs = self._prepare_inputs([messages])
        generated_ids = self.model.generate(
            **inputs, max_new_tokens=self.max_new_tokens,
        )
        outputs = self._decode_outputs(generated_ids, inputs["input_ids"])
        return outputs[0]

    @torch.no_grad()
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
        generated_ids = self.model.generate(
            **inputs, max_new_tokens=self.max_new_tokens,
        )
        return self._decode_outputs(generated_ids, inputs["input_ids"])
