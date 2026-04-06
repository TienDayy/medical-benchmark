from baselines.base_method import BaseMethod
from baselines.rag_retrieval.retriever import ImageRetriever
from baselines.knowledge_graph.kg_retriever import KGRetriever
from models.base_model import BaseModelInference
from data_loader.dataset import DataPoint
from prompts.prompt_templates import PromptTemplates
from utils.logger import setup_logger

logger = setup_logger(__name__)


class RAGKGInference(BaseMethod):
    """
    Combined RAG + KG inference.

    Retrieves similar image descriptions (RAG) and structured clinical
    knowledge (KG) and combines both in a single prompt.
    """

    SYSTEM_PROMPT = (
        "You are an expert ENT (Ear, Nose, and Throat) physician. "
        "Provide detailed clinical descriptions of endoscopic images."
    )

    def __init__(
        self,
        model: BaseModelInference,
        img_retriever: ImageRetriever,
        kg_retriever: KGRetriever,
        top_k: int = 3,
        kg_top_k: int = 10,
    ):
        self.model = model
        self.img_retriever = img_retriever
        self.kg_retriever = kg_retriever
        self.top_k = top_k
        self.kg_top_k = kg_top_k

    def _format_retrieved(self, results: list[dict]) -> str:
        lines = []
        for i, r in enumerate(results, 1):
            lines.append(f"[Case {i}] ({r['classification']}, {r['abnormality_type']}): {r['description_en']}")
        return "\n".join(lines)

    def _build_prompt(self, data_point: DataPoint, image) -> str:
        # RAG: retrieve similar images
        retrieved = self.img_retriever.retrieve(image, top_k=self.top_k)
        rag_desc = self._format_retrieved(retrieved)

        # KG: retrieve organ-level triples
        kg_triples = self.kg_retriever.retrieve_by_organ(data_point.organ, top_k=self.kg_top_k)
        kg_context = KGRetriever.format_triples_for_prompt(kg_triples)

        return PromptTemplates.format_rag_kg_combined(
            organ=data_point.organ,
            classification=data_point.classification,
            kg_context=kg_context,
            retrieved_descriptions=rag_desc,
        )

    def inference(self, data_point: DataPoint) -> str:
        image = data_point.load_image()
        prompt = self._build_prompt(data_point, image)
        return self.model(image, prompt, system_prompt=self.SYSTEM_PROMPT)

    def batch_inference(self, data_points: list[DataPoint]) -> list[str]:
        images = []
        prompts = []
        for dp in data_points:
            image = dp.load_image()
            prompt = self._build_prompt(dp, image)
            images.append(image)
            prompts.append(prompt)
        return self.model.batch_call(images, prompts, system_prompt=self.SYSTEM_PROMPT)
