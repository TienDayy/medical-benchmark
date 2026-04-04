from abc import ABC, abstractmethod
from data_loader.dataset import DataPoint


class BaseModelTrainer(ABC):
    """
    Abstract interface for model fine-tuning.
    Implement this for each model backend (MedGemma, Qwen-VL, LLaVA, etc.).
    """

    @abstractmethod
    def train(
        self,
        train_data: list[DataPoint],
        val_data: list[DataPoint] = None,
        output_dir: str = "./lora_adapter",
    ):
        """
        Fine-tune the model on training data and save the adapter.

        Args:
            train_data: List of training DataPoints.
            val_data: Optional list of validation DataPoints.
            output_dir: Directory to save the trained adapter.
        """
        pass
