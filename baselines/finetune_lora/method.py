from baselines.base_method import BaseMethod
from models.base_model import BaseModelInference
from data_loader.dataset import DataPoint
from prompts.prompt_templates import PromptTemplates
from utils.logger import setup_logger

logger = setup_logger(__name__)


class FinetuneLoRA(BaseMethod):
    """
    Baseline 2: LoRA Fine-tuned Inference.

    Uses the same model wrapper as DirectInference, but loaded with
    a LoRA adapter trained on the ENT dataset.
    """

    SYSTEM_PROMPT = (
        "You are an expert ENT (Ear, Nose, and Throat) physician. "
        "Provide detailed clinical descriptions of endoscopic images."
    )

    def __init__(self, model: BaseModelInference):
        """
        Args:
            model: A model wrapper loaded with LoRA adapter
                   (e.g. MedGemmaInference(adapter_path=...)).
        """
        self.model = model

    def _build_prompt(self, data_point: DataPoint) -> str:
        return PromptTemplates.format_finetune_lora(
            organ=data_point.organ,
            classification=data_point.classification,
        )

    def inference(self, data_point: DataPoint) -> str:
        image = data_point.load_image()
        prompt = self._build_prompt(data_point)
        return self.model(image, prompt, system_prompt=self.SYSTEM_PROMPT)

    def batch_inference(self, data_points: list[DataPoint]) -> list[str]:
        images = [dp.load_image() for dp in data_points]
        prompts = [self._build_prompt(dp) for dp in data_points]
        return self.model.batch_call(images, prompts, system_prompt=self.SYSTEM_PROMPT)
