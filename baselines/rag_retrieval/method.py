from baselines.base_method import BaseMethod
from baselines.rag_retrieval.retriever import ImageRetriever
from models.base_model import BaseModelInference
from data_loader.dataset import DataPoint
from prompts.prompt_templates import PromptTemplates
from utils.logger import setup_logger

logger = setup_logger(__name__)


class RAGInference(BaseMethod):
    """
    Baseline 3: Retrieval-Augmented Generation.

    Retrieves similar images from the training set using MedSigLIP + FAISS,
    then includes their descriptions as context in the prompt.
    Works with any model wrapper (base MedGemma or LoRA fine-tuned).
    """

    SYSTEM_PROMPT = (
        "You are an expert ENT (Ear, Nose, and Throat) physician. "
        "Provide detailed clinical descriptions of endoscopic images."
    )

    def __init__(
        self,
        model: BaseModelInference,
        retriever: ImageRetriever,
        top_k: int = 3,
    ):
        self.model = model
        self.retriever = retriever
        self.top_k = top_k

    def _format_retrieved(self, results: list[dict]) -> str:
        """Format retrieved descriptions for insertion into prompt."""
        lines = []
        for i, r in enumerate(results, 1):
            lines.append(f"[Case {i}] ({r['classification']}, {r['abnormality_type']}): {r['description_en']}")
        return "\n".join(lines)

    def _build_prompt(self, data_point: DataPoint, retrieved: list[dict]) -> str:
        descriptions = self._format_retrieved(retrieved)
        return PromptTemplates.format_rag_retrieval(
            organ=data_point.organ,
            classification=data_point.classification,
            retrieved_descriptions=descriptions,
        )

    def inference(self, data_point: DataPoint) -> str:
        image = data_point.load_image()
        retrieved = self.retriever.retrieve(image, top_k=self.top_k)
        prompt = self._build_prompt(data_point, retrieved)
        return self.model(image, prompt, system_prompt=self.SYSTEM_PROMPT)

    def batch_inference(self, data_points: list[DataPoint]) -> list[str]:
        """Batch inference: retrieve per-sample, then batch generate."""
        images = []
        prompts = []
        for dp in data_points:
            image = dp.load_image()
            retrieved = self.retriever.retrieve(image, top_k=self.top_k)
            prompt = self._build_prompt(dp, retrieved)
            images.append(image)
            prompts.append(prompt)
        return self.model.batch_call(images, prompts, system_prompt=self.SYSTEM_PROMPT)
