import torch
from transformers import pipeline, AutoProcessor, AutoModelForImageTextToText
from peft import PeftModel
from PIL import Image

from models.base_model import BaseModelInference
from utils.logger import setup_logger

logger = setup_logger(__name__)


class MedGemmaInference(BaseModelInference):
    """
    Model wrapper for google/medgemma-4b-it (or compatible variants).
    Supports both base model and LoRA adapter loading via pipeline API.
    """

    def __init__(
        self,
        model_path: str = "google/medgemma-4b-it",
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

        if adapter_path:
            # Load base model + merge LoRA adapter via PEFT
            logger.info(f"Loading MedGemma base model from {model_path} ...")
            base_model = AutoModelForImageTextToText.from_pretrained(
                model_path,
                torch_dtype=torch_dtype,
            )
            logger.info(f"Loading LoRA adapter from {adapter_path} ...")
            model = PeftModel.from_pretrained(base_model, adapter_path)
            model = model.merge_and_unload()
            model = model.to(device)

            processor = AutoProcessor.from_pretrained(model_path)
            processor.tokenizer.padding_side = "left"
            self.pipe = pipeline(
                "image-text-to-text",
                model=model,
                processor=processor,
                torch_dtype=torch_dtype,
                device=device,
                batch_size=batch_size,
            )
        else:
            # Load base model directly
            logger.info(f"Loading MedGemma base model from {model_path} ...")
            self.pipe = pipeline(
                "image-text-to-text",
                model=model_path,
                torch_dtype=torch_dtype,
                device=device,
                batch_size=batch_size,
            )

        # Deterministic generation
        self.pipe.model.generation_config.do_sample = False
        logger.info("MedGemma model loaded successfully.")

    def _build_messages(self, image: Image.Image, prompt: str, system_prompt: str = None) -> list[dict]:
        """Build chat messages for a single image+prompt pair."""
        messages = []
        if system_prompt:
            messages.append({
                "role": "system",
                "content": [{"type": "text", "text": system_prompt}],
            })
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image", "image": image},
            ],
        })
        return messages

    def __call__(self, image: Image.Image, prompt: str, system_prompt: str = None) -> str:
        """Single image inference."""
        messages = self._build_messages(image, prompt, system_prompt)
        output = self.pipe(text=messages, max_new_tokens=self.max_new_tokens)
        return output[0]["generated_text"][-1]["content"].strip()

    def batch_call(
        self,
        images: list[Image.Image],
        prompts: list[str],
        system_prompt: str = None,
    ) -> list[str]:
        """Batch inference using pipeline (parallel on GPU)."""
        messages_batch = [
            self._build_messages(img, prompt, system_prompt)
            for img, prompt in zip(images, prompts)
        ]
        outputs = self.pipe(text=messages_batch, max_new_tokens=self.max_new_tokens)
        return [out[0]["generated_text"][-1]["content"].strip() for out in outputs]
