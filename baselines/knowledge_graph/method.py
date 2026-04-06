from baselines.base_method import BaseMethod
from baselines.knowledge_graph.kg_retriever import KGRetriever
from models.base_model import BaseModelInference
from data_loader.dataset import DataPoint
from prompts.prompt_templates import PromptTemplates
from utils.logger import setup_logger

logger = setup_logger(__name__)


class KGInference(BaseMethod):
    """
    Baseline 4: Knowledge Graph-enhanced Inference.

    Two modes:
    - pattern_a: Single pass. Query KG by organ label, inject triples into prompt.
    - pattern_b: Two passes. Generate draft, extract entities, query KG for
                 co-occurring findings, then refine with enriched prompt.
    """

    SYSTEM_PROMPT = (
        "You are an expert ENT (Ear, Nose, and Throat) physician. "
        "Provide detailed clinical descriptions of endoscopic images."
    )

    def __init__(
        self,
        model: BaseModelInference,
        retriever: KGRetriever,
        kg_mode: str = "pattern_b",
        top_k: int = 15,
    ):
        self.model = model
        self.retriever = retriever
        self.kg_mode = kg_mode
        self.top_k = top_k

    # ------------------------------------------------------------------ #
    #  Pattern A: Label lookup (single VLM pass)
    # ------------------------------------------------------------------ #

    def _inference_pattern_a(self, data_point: DataPoint) -> str:
        image = data_point.load_image()
        triples = self.retriever.retrieve_by_organ(data_point.organ, top_k=self.top_k)
        kg_context = KGRetriever.format_triples_for_prompt(triples)
        prompt = PromptTemplates.format_knowledge_graph(
            organ=data_point.organ,
            classification=data_point.classification,
            kg_context=kg_context,
        )
        return self.model(image, prompt, system_prompt=self.SYSTEM_PROMPT)

    # ------------------------------------------------------------------ #
    #  Pattern B: Draft-then-refine (two VLM passes)
    # ------------------------------------------------------------------ #

    def _inference_pattern_b(self, data_point: DataPoint) -> str:
        image = data_point.load_image()

        # Pass 1: Generate draft (same prompt as direct inference)
        draft_prompt = PromptTemplates.format_direct_inference(
            organ=data_point.organ,
            classification=data_point.classification,
        )
        draft = self.model(image, draft_prompt, system_prompt=self.SYSTEM_PROMPT)

        # Extract entities from draft
        entities = self.retriever.extract_entities_from_text(draft)

        if not entities:
            # No entities found, return draft as-is
            return draft

        # Query KG for co-occurring findings
        triples = self.retriever.retrieve_by_entities(
            entities, organ=data_point.organ, top_k=self.top_k
        )

        if not triples:
            return draft

        kg_context = KGRetriever.format_triples_for_prompt(triples)

        # Pass 2: Refine with KG context
        refine_prompt = PromptTemplates.format_knowledge_graph_refine(
            organ=data_point.organ,
            classification=data_point.classification,
            draft=draft,
            kg_context=kg_context,
        )
        return self.model(image, refine_prompt, system_prompt=self.SYSTEM_PROMPT)

    # ------------------------------------------------------------------ #
    #  Public interface
    # ------------------------------------------------------------------ #

    def inference(self, data_point: DataPoint) -> str:
        if self.kg_mode == "pattern_a":
            return self._inference_pattern_a(data_point)
        else:
            return self._inference_pattern_b(data_point)

    def batch_inference(self, data_points: list[DataPoint]) -> list[str]:
        if self.kg_mode == "pattern_a":
            return self._batch_pattern_a(data_points)
        else:
            return self._batch_pattern_b(data_points)

    def _batch_pattern_b(self, data_points: list[DataPoint]) -> list[str]:
        """Batch inference for Pattern B: batch Pass 1, then batch Pass 2."""
        images = [dp.load_image() for dp in data_points]
        draft_prompts = [
            PromptTemplates.format_direct_inference(
                organ=dp.organ, classification=dp.classification,
            )
            for dp in data_points
        ]
        drafts = self.model.batch_call(images, draft_prompts, system_prompt=self.SYSTEM_PROMPT)

        refine_prompts = []
        for dp, draft in zip(data_points, drafts):
            entities = self.retriever.extract_entities_from_text(draft)
            if not entities:
                refine_prompts.append(draft_prompts[data_points.index(dp)])
                continue
            triples = self.retriever.retrieve_by_entities(
                entities, organ=dp.organ, top_k=self.top_k
            )
            if not triples:
                refine_prompts.append(draft_prompts[data_points.index(dp)])
                continue
            kg_context = KGRetriever.format_triples_for_prompt(triples)
            refine_prompts.append(PromptTemplates.format_knowledge_graph_refine(
                organ=dp.organ, classification=dp.classification,
                draft=draft, kg_context=kg_context,
            ))

        return self.model.batch_call(images, refine_prompts, system_prompt=self.SYSTEM_PROMPT)

    def _batch_pattern_a(self, data_points: list[DataPoint]) -> list[str]:
        """Batch inference for Pattern A."""
        images = []
        prompts = []
        for dp in data_points:
            triples = self.retriever.retrieve_by_organ(dp.organ, top_k=self.top_k)
            kg_context = KGRetriever.format_triples_for_prompt(triples)
            prompt = PromptTemplates.format_knowledge_graph(
                organ=dp.organ,
                classification=dp.classification,
                kg_context=kg_context,
            )
            images.append(dp.load_image())
            prompts.append(prompt)
        return self.model.batch_call(images, prompts, system_prompt=self.SYSTEM_PROMPT)
