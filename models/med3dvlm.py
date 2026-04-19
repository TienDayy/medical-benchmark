"""
Med3DVLM inference wrapper for the medical benchmark.

Med3DVLM is a 3D Vision-Language Model that combines a DCFormer vision encoder,
a Mixer projector, and a Qwen2.5 LLM backbone. It is designed for 3D medical
images (CT/MRI in NIfTI format) but can also accept 2D PIL images via pseudo-3D
conversion (repeated slices).

Requirements:
    - The Med3DVLM repository must be accessible. Set the MED3DVLM_PATH
      environment variable or place it as a sibling directory to medical-benchmark.
    - Dependencies: SimpleITK, monai, peft, transformers

Usage:
    # From a merged HuggingFace model (after merge_lora_weights_and_save_hf_model)
    model = Med3DVLMInference(model_path="./models/Med3DVLM-Qwen-2.5-7B")

    # With a LoRA adapter on top of a merged model
    model = Med3DVLMInference(
        model_path="./models/Med3DVLM-Qwen-2.5-7B",
        adapter_path="./lora_adapter",
    )

    # Native 3D NIfTI inference
    result = model.infer_3d("scan.nii.gz", "Describe the findings.")

    # 2D PIL image inference (benchmark interface)
    result = model(pil_image, "Describe the findings.", system_prompt="...")
"""

import os
import sys

import numpy as np
import torch
from PIL import Image

from models.base_model import BaseModelInference
from utils.logger import setup_logger

logger = setup_logger(__name__)

_MED3DVLM_REGISTERED = False


def _ensure_med3dvlm_imports():
    """Import Med3DVLM model classes so they are registered with AutoConfig.

    The VLMQwenConfig/VLMQwenForCausalLM classes must be registered before
    ``AutoModelForCausalLM.from_pretrained`` can load a Med3DVLM checkpoint
    whose ``config.json`` has ``"model_type": "vlm_qwen"``.
    """
    global _MED3DVLM_REGISTERED
    if _MED3DVLM_REGISTERED:
        return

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

    # This import registers VLMQwenConfig and VLMQwenForCausalLM with
    # transformers AutoConfig / AutoModelForCausalLM.
    from src.model.llm.qwen import VLMQwenForCausalLM  # noqa: F401

    _MED3DVLM_REGISTERED = True
    logger.info(f"Med3DVLM model classes registered from {med3dvlm_path}")


class Med3DVLMInference(BaseModelInference):
    """
    Model wrapper for Med3DVLM (3D Vision-Language Model with Qwen backbone).

    Supports:
      - Merged HuggingFace model (after ``merge_lora_weights_and_save_hf_model.py``)
      - Merged model + additional LoRA adapter
      - 3D NIfTI images (native) and 2D PIL images (pseudo-3D conversion)
    """

    def __init__(
        self,
        model_path: str,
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

        # Register Med3DVLM model classes with transformers
        _ensure_med3dvlm_imports()

        from transformers import AutoModelForCausalLM, AutoTokenizer

        # --- Tokenizer ---
        logger.info(f"Loading Med3DVLM tokenizer from {model_path} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            model_max_length=max_new_tokens,
            padding_side="right",
            use_fast=False,
            trust_remote_code=True,
        )

        # --- Model ---
        if adapter_path:
            from peft import PeftModel

            logger.info(f"Loading Med3DVLM base model from {model_path} ...")
            base_model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch_dtype,
                device_map=device,
                trust_remote_code=True,
            )
            logger.info(f"Loading LoRA adapter from {adapter_path} ...")
            model = PeftModel.from_pretrained(base_model, adapter_path)
            self.model = model.merge_and_unload()
        else:
            logger.info(f"Loading Med3DVLM model from {model_path} ...")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch_dtype,
                device_map=device,
                trust_remote_code=True,
            )

        # Number of image patch tokens the projector outputs
        self.proj_out_num = getattr(
            self.model.get_model().config, "proj_out_num", 256
        )

        self.model.eval()
        logger.info(
            f"Med3DVLM loaded successfully. proj_out_num={self.proj_out_num}"
        )

    # ------------------------------------------------------------------
    # Image helpers
    # ------------------------------------------------------------------

    def _load_nifti(self, path: str) -> torch.Tensor:
        """Load a 3D medical image (NIfTI/NRRD) and return ``(1, 1, 128, 256, 256)``.

        Preprocessing matches the Med3DVLM training pipeline:
        1. Read with SimpleITK (supports .nii, .nii.gz, .nrrd)
        2. Normalize to [0, 1]
        3. Crop foreground
        4. Resize to (128, 256, 256)
        """
        import SimpleITK as sitk
        import monai.transforms as mtf

        image = sitk.ReadImage(path)
        arr = sitk.GetArrayFromImage(image).astype(np.float32)  # (D, H, W)
        arr = np.expand_dims(arr, axis=0)  # (1, D, H, W)

        # Normalize to [0, 1]
        arr = arr - arr.min()
        arr = arr / np.clip(arr.max(), a_min=1e-8, a_max=None)

        # Crop foreground + resize to training resolution
        transform = mtf.Compose([
            mtf.CropForeground(allow_smaller=True),
            mtf.Resize(spatial_size=[128, 256, 256], mode="bilinear"),
            mtf.ToTensor(dtype=torch.float),
        ])
        arr = transform(arr)  # (1, 128, 256, 256)

        return arr.unsqueeze(0).to(  # (1, 1, 128, 256, 256)
            dtype=self.torch_dtype, device=self.device
        )

    def _pil_to_3d(self, image: Image.Image) -> torch.Tensor:
        """Convert a 2D PIL image to a pseudo-3D tensor ``(1, 1, 128, 256, 256)``.

        The 2D image is converted to grayscale, resized to 256x256, normalised
        to [0, 1], and repeated 128 times along the depth axis.

        .. note::
            Med3DVLM is trained on real 3D CT/MRI volumes. Pseudo-3D conversion
            may produce suboptimal results compared to native 3D input.
        """
        img = image.convert("L").resize((256, 256))
        arr = np.array(img, dtype=np.float32) / 255.0
        volume = np.stack([arr] * 128, axis=0)  # (128, 256, 256)
        volume = np.expand_dims(volume, axis=0)  # (1, 128, 256, 256)
        return (
            torch.from_numpy(volume)
            .unsqueeze(0)  # (1, 1, 128, 256, 256)
            .to(dtype=self.torch_dtype, device=self.device)
        )

    # ------------------------------------------------------------------
    # Tokenisation
    # ------------------------------------------------------------------

    def _build_input_ids(self, prompt: str) -> torch.Tensor:
        """Prepend ``<im_patch>`` tokens and tokenise the prompt."""
        image_tokens = "<im_patch>" * self.proj_out_num
        input_txt = image_tokens + prompt
        return self.tokenizer(input_txt, return_tensors="pt")["input_ids"].to(
            device=self.device
        )

    # ------------------------------------------------------------------
    # BaseModelInference interface (2D PIL images)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def __call__(
        self,
        image: Image.Image,
        prompt: str,
        system_prompt: str = None,
    ) -> str:
        """Run inference on a single 2D PIL image (pseudo-3D conversion)."""
        image_tensor = self._pil_to_3d(image)

        full_prompt = f"{system_prompt}\n{prompt}" if system_prompt else prompt
        input_ids = self._build_input_ids(full_prompt)

        output = self.model.generate(
            images=image_tensor,
            inputs=input_ids,
            max_new_tokens=self.max_new_tokens,
            do_sample=True,
            top_p=0.9,
            temperature=1.0,
        )
        return self.tokenizer.batch_decode(output, skip_special_tokens=True)[
            0
        ].strip()

    @torch.no_grad()
    def batch_call(
        self,
        images: list[Image.Image],
        prompts: list[str],
        system_prompt: str = None,
    ) -> list[str]:
        """Batch inference (sequential — Med3DVLM processes one volume at a time)."""
        return [
            self(img, prompt, system_prompt)
            for img, prompt in zip(images, prompts)
        ]

    # ------------------------------------------------------------------
    # Native 3D NIfTI inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def infer_3d(self, image_path: str, question: str) -> str:
        """Run inference on a 3D NIfTI image (the primary Med3DVLM use case).

        Args:
            image_path: Path to a ``.nii`` or ``.nii.gz`` file.
            question: The text question / prompt.

        Returns:
            Generated text string.
        """
        image_tensor = self._load_nifti(image_path)
        input_ids = self._build_input_ids(question)

        output = self.model.generate(
            images=image_tensor,
            inputs=input_ids,
            max_new_tokens=256,
            do_sample=False,
            top_p=None,
            temperature=1.0,
        )
        return self.tokenizer.batch_decode(output, skip_special_tokens=True)[
            0
        ].strip()
