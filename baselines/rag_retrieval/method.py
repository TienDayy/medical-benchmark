import torch
from transformers import AutoModelForCausalLM, AutoProcessor

from baselines.base_method import BaseMethod
from data_loader.dataset import DataPoint
from prompts.prompt_templates import PromptTemplates
from utils.logger import setup_logger

logger = setup_logger(__name__)


class RAGInference(BaseMethod):
    """
    Baseline 3: Retrieval-Augmented Generation.

    Retrieves similar images from the training set using a vector index,
    then includes their descriptions as context in the prompt.
    """

    def __init__(
        self,
        model_path: str,
        index_path: str,
        image_dir: str,
        top_k: int = 3,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float16,
        max_new_tokens: int = 512,
    ):
        self.model_path = model_path
        self.index_path = index_path
        self.image_dir = image_dir
        self.top_k = top_k
        self.device = device
        self.torch_dtype = torch_dtype
        self.max_new_tokens = max_new_tokens

        # TODO: Load VLM, load FAISS index, load retriever
        pass

    def inference(self, data_point: DataPoint) -> str:
        # TODO: Retrieve similar images, build RAG prompt, generate description
        pass
