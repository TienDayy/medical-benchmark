import torch
from transformers import AutoModelForCausalLM, AutoProcessor

from baselines.base_method import BaseMethod
from data_loader.dataset import DataPoint
from prompts.prompt_templates import PromptTemplates
from utils.logger import setup_logger

logger = setup_logger(__name__)


class KGInference(BaseMethod):
    """
    Baseline 4: Knowledge Graph-enhanced Inference.

    Uses a medical knowledge graph to provide structured context
    about ENT conditions, which is included in the prompt.
    """

    def __init__(
        self,
        model_path: str,
        kg_path: str,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float16,
        max_new_tokens: int = 512,
    ):
        self.model_path = model_path
        self.kg_path = kg_path
        self.device = device
        self.torch_dtype = torch_dtype
        self.max_new_tokens = max_new_tokens

        # TODO: Load VLM, load knowledge graph
        pass

    def inference(self, data_point: DataPoint) -> str:
        # TODO: Query KG for relevant context, build prompt, generate description
        pass
