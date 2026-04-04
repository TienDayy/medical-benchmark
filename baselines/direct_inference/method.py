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
    directly generates a clinical description from an ENT image + prompt.
    """

    SYSTEM_PROMPT = (
        "You are an expert ENT (Ear, Nose, and Throat) physician. "
        "Provide detailed clinical descriptions of endoscopic images."
    )

    def __init__(
        self,
        model: BaseModelInference,
        prompt_mode: str = "detailed",
    ):
        self.model = model
        self.prompt_mode = prompt_mode

    def _build_prompt(self, data_point: DataPoint) -> str:
        if self.prompt_mode == "detailed":
            return PromptTemplates.format_direct_inference(
                organ=data_point.organ,
                classification=data_point.classification,
                abnormality_type=data_point.abnormality_type,
            )
        else:
            return PromptTemplates.format_direct_inference_simple(
                organ=data_point.organ,
            )

    def inference(self, data_point: DataPoint) -> str:
        image = data_point.load_image()
        prompt = self._build_prompt(data_point)
        return self.model(image, prompt, system_prompt=self.SYSTEM_PROMPT)

    def batch_inference(self, data_points: list[DataPoint]) -> list[str]:
        """Batch inference using model's batch_call."""
        images = [dp.load_image() for dp in data_points]
        prompts = [self._build_prompt(dp) for dp in data_points]
        return self.model.batch_call(images, prompts, system_prompt=self.SYSTEM_PROMPT)
