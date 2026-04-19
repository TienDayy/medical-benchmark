from baselines.base_method import BaseMethod
from models.base_model import BaseModelInference
from data_loader.dataset import DataPoint
from prompts.prompt_templates import PromptTemplates
from utils.logger import setup_logger

logger = setup_logger(__name__)


class DirectInference(BaseMethod):
    """
    Baseline 1: Direct Inference.

    Takes any model wrapper (MedGemmaInference, or future ones) and
    directly generates a clinical description from an image + prompt.

    Supports two dataset types:
      - "ent": 2D endoscopic images (default)
      - "ct":  3D NRRD volumes via Med3DVLM's native infer_3d path
    """

    SYSTEM_PROMPT = (
        "You are an expert ENT (Ear, Nose, and Throat) physician. "
        "Provide detailed clinical descriptions of endoscopic images."
    )

    def __init__(
        self,
        model: BaseModelInference,
        prompt_mode: str = "detailed",
        dataset_type: str = "ent",
        ct_retriever=None,
        top_k: int = 3,
    ):
        self.model = model
        self.prompt_mode = prompt_mode
        self.dataset_type = dataset_type
        self.ct_retriever = ct_retriever
        self.top_k = top_k

    # ---- ENT prompts ----

    def _build_prompt(self, data_point: DataPoint) -> str:
        if self.prompt_mode == "detailed":
            return PromptTemplates.format_direct_inference(
                organ=data_point.organ,
                classification=data_point.classification,
            )
        else:
            return PromptTemplates.format_direct_inference_simple(
                organ=data_point.organ,
            )

    # ---- CT prompts ----

    def _build_ct_prompt(self, data_point=None) -> str:
        if self.ct_retriever and data_point:
            retrieved = self.ct_retriever.retrieve(data_point.image_path, top_k=self.top_k)
            lines = [f"[Case {i+1}]: {r['conclusion']}" for i, r in enumerate(retrieved)]
            return PromptTemplates.CT_RAG_CONCLUSION.format(
                retrieved_conclusions="\n".join(lines),
            )
        return PromptTemplates.format_ct_direct_conclusion()

    # ---- inference ----

    def inference(self, data_point) -> str:
        if self.dataset_type == "ct":
            return self._inference_ct(data_point)
        image = data_point.load_image()
        prompt = self._build_prompt(data_point)
        return self.model(image, prompt, system_prompt=self.SYSTEM_PROMPT)

    def _inference_ct(self, data_point) -> str:
        """Run inference on a 3D CT volume using infer_3d."""
        prompt = self._build_ct_prompt(data_point)
        return self.model.infer_3d(data_point.image_path, prompt)

    def batch_inference(self, data_points: list) -> list[str]:
        if self.dataset_type == "ct":
            return [self._inference_ct(dp) for dp in data_points]
        images = [dp.load_image() for dp in data_points]
        prompts = [self._build_prompt(dp) for dp in data_points]
        return self.model.batch_call(images, prompts, system_prompt=self.SYSTEM_PROMPT)
