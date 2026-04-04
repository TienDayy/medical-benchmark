from abc import ABC, abstractmethod
from PIL import Image


class BaseModelInference(ABC):
    """
    Abstract interface for vision-language model inference.
    Implement this for each model backend (MedGemma, Qwen-VL, LLaVA, etc.).
    """

    @abstractmethod
    def __call__(self, image: Image.Image, prompt: str, system_prompt: str = None) -> str:
        """
        Run inference on a single image with a text prompt.

        Args:
            image: PIL Image (RGB).
            prompt: The user text prompt.
            system_prompt: Optional system-level instruction.

        Returns:
            Generated text string.
        """
        pass

    @abstractmethod
    def batch_call(
        self,
        images: list[Image.Image],
        prompts: list[str],
        system_prompt: str = None,
    ) -> list[str]:
        """
        Run inference on a batch of images with text prompts.

        Args:
            images: List of PIL Images (RGB).
            prompts: List of user text prompts.
            system_prompt: Optional system-level instruction.

        Returns:
            List of generated text strings.
        """
        pass
