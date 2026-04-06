from baselines.base_method import BaseMethod
from baselines.rag_retrieval.retriever import ImageRetriever
from baselines.knowledge_graph.kg_retriever import KGRetriever
from models.base_model import BaseModelInference
from data_loader.dataset import DataPoint
from prompts.prompt_templates import PromptTemplates
from utils.logger import setup_logger

logger = setup_logger(__name__)


class RAGKGPatternBInference(BaseMethod):
    """
    Combined RAG + KG Pattern B inference (draft-then-refine).

    Pass 1: Generate draft from image
    Pass 2: Refine with KG entity triples + RAG similar descriptions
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

    def inference(self, data_point: DataPoint) -> str:
        image = data_point.load_image()

        # Pass 1: Generate draft
        draft_prompt = PromptTemplates.format_direct_inference(
            organ=data_point.organ,
            classification=data_point.classification,
        )
        draft = self.model(image, draft_prompt, system_prompt=self.SYSTEM_PROMPT)

        # Extract entities from draft -> query KG
        entities = self.kg_retriever.extract_entities_from_text(draft)
        kg_triples = self.kg_retriever.retrieve_by_entities(
            entities, organ=data_point.organ, top_k=self.kg_top_k
        )
        kg_context = KGRetriever.format_triples_for_prompt(kg_triples)

        # RAG: retrieve similar images
        retrieved = self.img_retriever.retrieve(image, top_k=self.top_k)
        rag_desc = self._format_retrieved(retrieved)

        # Pass 2: Refine with KG + RAG
        refine_prompt = PromptTemplates.format_rag_kg_refine(
            organ=data_point.organ,
            classification=data_point.classification,
            draft=draft,
            kg_context=kg_context,
            retrieved_descriptions=rag_desc,
        )
        return self.model(image, refine_prompt, system_prompt=self.SYSTEM_PROMPT)

    def batch_inference(self, data_points: list[DataPoint]) -> list[str]:
        # Pass 1: Batch draft generation
        images = [dp.load_image() for dp in data_points]
        draft_prompts = [
            PromptTemplates.format_direct_inference(
                organ=dp.organ, classification=dp.classification,
            )
            for dp in data_points
        ]
        drafts = self.model.batch_call(images, draft_prompts, system_prompt=self.SYSTEM_PROMPT)

        # Per-sample: extract entities, query KG, retrieve RAG
        refine_prompts = []
        for dp, image, draft in zip(data_points, images, drafts):
            entities = self.kg_retriever.extract_entities_from_text(draft)
            kg_triples = self.kg_retriever.retrieve_by_entities(
                entities, organ=dp.organ, top_k=self.kg_top_k
            )
            kg_context = KGRetriever.format_triples_for_prompt(kg_triples)
            retrieved = self.img_retriever.retrieve(image, top_k=self.top_k)
            rag_desc = self._format_retrieved(retrieved)
            refine_prompts.append(PromptTemplates.format_rag_kg_refine(
                organ=dp.organ, classification=dp.classification,
                draft=draft, kg_context=kg_context, retrieved_descriptions=rag_desc,
            ))

        # Pass 2: Batch refine
        return self.model.batch_call(images, refine_prompts, system_prompt=self.SYSTEM_PROMPT)
