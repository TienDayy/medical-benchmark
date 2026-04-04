from abc import ABC, abstractmethod
from data_loader.dataset import DataPoint


class BaseMethod(ABC):
    """Abstract base class for all ENT benchmark baselines."""

    @abstractmethod
    def inference(self, data_point: DataPoint) -> str:
        """
        Run inference on a single data point and return the generated description.

        Args:
            data_point: A DataPoint containing the image path and metadata.

        Returns:
            A string containing the generated clinical description.
        """
        pass

    def batch_inference(self, data_points: list[DataPoint]) -> list[str]:
        """
        Run inference on a batch of data points.
        Default implementation calls inference() sequentially.
        Subclasses can override for batch-optimized inference.
        """
        return [self.inference(dp) for dp in data_points]
