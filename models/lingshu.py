"""
Lingshu-7B inference wrapper.

Based on `lingshu-medical-mllm/Lingshu-7B` (Qwen2.5-VL architecture).
Used for 2D ENT direct inference. Not applicable to 3D CT (no 3D support).

Requires:
    - transformers >= 4.52.1 (per model card)
    - qwen_vl_utils (for process_vision_info)
    - flash_attn (optional; set `--attn sdpa` to disable)

Usage:
    model = LingshuInference(model_path="lingshu-medical-mllm/Lingshu-7B")
    out = model(pil_image, "Describe the findings.", system_prompt=None)
"""

import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel

from models.base_model import BaseModelInference
from utils.logger import setup_logger

logger = setup_logger(__name__)


class LingshuInference(BaseModelInference):
    """
    Model wrapper for Lingshu-7B (Qwen2.5-VL-7B medical fine-tune).
    Supports base model and optional LoRA adapter.
    """

    def __init__(
        self,
        model_path: str = "lingshu-medical-mllm/Lingshu-7B",
        adapter_path: str = None,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        max_new_tokens: int = 512,
        batch_size: int = 1,
        attn_implementation: str = "flash_attention_2",
    ):
        self.device = device
        self.torch_dtype = torch_dtype
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size

        logger.info(f"Loading Lingshu base model from {model_path} ...")
        try:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch_dtype,
                attn_implementation=attn_implementation,
                device_map="auto",
            )
        except (ImportError, ValueError) as e:
            # flash_attn not installed — fall back to sdpa
            logger.warning(
                f"Flash-attention not available ({e}); falling back to sdpa."
            )
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch_dtype,
                attn_implementation="sdpa",
                device_map="auto",
            )

        if adapter_path:
            logger.info(f"Loading LoRA adapter from {adapter_path} ...")
            model = PeftModel.from_pretrained(model, adapter_path)
            model = model.merge_and_unload()

        self.model = model
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(model_path)
        # Lingshu uses Qwen2.5-VL tokenizer — pad on left for batch decoding
        self.processor.tokenizer.padding_side = "left"

        # Deterministic generation by default
        self.model.generation_config.do_sample = False

        logger.info("Lingshu model loaded successfully.")

    # ------------------------------------------------------------------
    # Message building (Qwen2.5-VL chat template)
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
        try:
            from qwen_vl_utils import process_vision_info
        except ImportError as e:
            raise ImportError(
                "qwen_vl_utils is required for LingshuInference. "
                "Install with: pip install qwen-vl-utils"
            ) from e

        texts = [
            self.processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
            )
            for msgs in messages_list
        ]

        images_per_msg, videos_per_msg = [], []
        for msgs in messages_list:
            img_in, vid_in = process_vision_info(msgs)
            images_per_msg.append(img_in)
            videos_per_msg.append(vid_in)

        # Flatten: Qwen2.5-VL processor expects flat lists
        all_images = []
        for imgs in images_per_msg:
            if imgs is not None:
                all_images.extend(imgs if isinstance(imgs, list) else [imgs])
        all_videos = []
        for vids in videos_per_msg:
            if vids is not None:
                all_videos.extend(vids if isinstance(vids, list) else [vids])

        inputs = self.processor(
            text=texts,
            images=all_images if all_images else None,
            videos=all_videos if all_videos else None,
            padding=True,
            return_tensors="pt",
        )
        return inputs.to(self.model.device)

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
        trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output = self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return output[0].strip()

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
        trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        outputs = self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return [o.strip() for o in outputs]
