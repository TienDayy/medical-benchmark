import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from peft import PeftModel

from baselines.base_method import BaseMethod
from data_loader.dataset import DataPoint
from prompts.prompt_templates import PromptTemplates
from utils.logger import setup_logger

logger = setup_logger(__name__)


class FinetuneLoRA(BaseMethod):
    """
    Baseline 2: LoRA Fine-tuned Inference.

    Loads a base VLM with a LoRA adapter trained on the ENT training set,
    then generates descriptions using the same direct inference approach.
    """

    def __init__(
        self,
        model_path: str,
        adapter_path: str,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float16,
        max_new_tokens: int = 512,
    ):
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.device = device
        self.torch_dtype = torch_dtype
        self.max_new_tokens = max_new_tokens

        # TODO: Load base model, apply LoRA adapter, load processor
        pass

    def inference(self, data_point: DataPoint) -> str:
        # TODO: Build prompt, process image, generate description with LoRA model
        pass
