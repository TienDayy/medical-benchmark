import json
import os
from dataclasses import dataclass
from typing import List, Optional
from PIL import Image


@dataclass
class DataPoint:
    """Represents a single ENT image data point."""
    image_path: str
    classification: str  # e.g. "ear-left", "nose-right", "throat", "vc-open"
    organ: str           # e.g. "ear", "nose", "throat", "vc"
    abnormality_type: str  # "normal" or "abnormal"
    description: str     # Vietnamese description (ground truth)
    description_en: str  # English description (ground truth)

    def load_image(self) -> Image.Image:
        """Load and return the PIL Image."""
        return Image.open(self.image_path).convert("RGB")


class ENTDataset:
    """
    Loads the ENT benchmark dataset.

    Args:
        dataset_dir: Path to the directory containing the JSON annotation files
                     (ear-progress.json, nose-progress.json, etc.)
        image_dir: Path to the directory containing ENT images.
        split_dir: Path to the directory containing train/test split ID files.
                   Should contain 'train/' and 'test/' subdirectories with
                   ear.json, nose.json, throat.json, vc.json in each.
    """

    ORGANS = ["ear", "nose", "throat", "vc"]

    def __init__(
        self,
        dataset_dir: str,
        image_dir: str,
        split_dir: str,
    ):
        self.dataset_dir = dataset_dir
        self.image_dir = image_dir
        self.split_dir = split_dir

        # Load all annotations indexed by filename
        self._annotations = self._load_annotations()

    def _load_annotations(self) -> dict:
        """Load all annotation JSON files and index by image filename."""
        annotations = {}
        for organ in self.ORGANS:
            json_path = os.path.join(self.dataset_dir, f"{organ}-progress.json")
            if not os.path.exists(json_path):
                continue
            with open(json_path, "r", encoding="utf-8") as f:
                records = json.load(f)
            for record in records:
                annotations[record["Path"]] = {
                    "classification": record["Classification"],
                    "type": record["Type"],
                    "description": record["Description"],
                    "description_en": record["DescriptionEN"],
                    "organ": organ,
                }
        return annotations

    def _load_split_ids(self, split: str) -> List[str]:
        """Load image IDs for a given split (train or test)."""
        all_ids = []
        for organ in self.ORGANS:
            json_path = os.path.join(self.split_dir, split, f"{organ}.json")
            if not os.path.exists(json_path):
                continue
            with open(json_path, "r", encoding="utf-8") as f:
                ids = json.load(f)
            all_ids.extend(ids)
        return all_ids

    def _build_datapoints(self, image_ids: List[str]) -> List[DataPoint]:
        """Convert a list of image IDs into DataPoint objects."""
        datapoints = []
        for img_id in image_ids:
            if img_id not in self._annotations:
                continue
            ann = self._annotations[img_id]
            image_path = os.path.join(self.image_dir, img_id)
            if not os.path.exists(image_path):
                continue
            datapoints.append(DataPoint(
                image_path=image_path,
                classification=ann["classification"],
                organ=ann["organ"],
                abnormality_type=ann["type"],
                description=ann["description"],
                description_en=ann["description_en"],
            ))
        return datapoints

    def get_train_data(self) -> List[DataPoint]:
        """Return all training DataPoints."""
        ids = self._load_split_ids("train")
        return self._build_datapoints(ids)

    def get_test_data(self) -> List[DataPoint]:
        """Return all test DataPoints."""
        ids = self._load_split_ids("test")
        return self._build_datapoints(ids)

    def get_train_data_by_organ(self, organ: str) -> List[DataPoint]:
        """Return training DataPoints filtered by organ."""
        return [dp for dp in self.get_train_data() if dp.organ == organ]

    def get_test_data_by_organ(self, organ: str) -> List[DataPoint]:
        """Return test DataPoints filtered by organ."""
        return [dp for dp in self.get_test_data() if dp.organ == organ]
