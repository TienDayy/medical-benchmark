"""
CT Dataset loader for MasHene_65.

Loads train/test splits from JSON mapping files where each entry maps
an image ID to a translated clinical conclusion. Images are NRRD 3D
volumes stored across train/, val/, and test/ subdirectories.
"""

import json
import os
from dataclasses import dataclass
from typing import List


@dataclass
class CTDataPoint:
    """Represents a single CT scan data point."""
    image_id: str
    image_path: str       # Full path to .nrrd file
    conclusion: str       # English clinical conclusion (ground truth)

    def __repr__(self) -> str:
        return f"CTDataPoint(id={self.image_id}, path={self.image_path})"


class CTDataset:
    """
    Loads the MasHene_65 CT dataset.

    Args:
        image_dir: Root of the CT_dataset directory containing train/, val/,
                   test/ subdirectories, each with an images/ folder.
        test_mapping_path: Path to test_mapping_translated.json
        train_mapping_path: Path to train_mapping_translated.json
    """

    IMAGE_SUBDIRS = ["train/images", "val/images", "test/images"]

    def __init__(
        self,
        image_dir: str,
        test_mapping_path: str,
        train_mapping_path: str,
    ):
        self.image_dir = image_dir
        self.test_mapping_path = test_mapping_path
        self.train_mapping_path = train_mapping_path

        # Build a lookup: image_id -> full path to .nrrd file
        self._image_paths = self._index_images()

    def _index_images(self) -> dict:
        """Scan all image subdirectories and index by image ID."""
        index = {}
        for subdir in self.IMAGE_SUBDIRS:
            dir_path = os.path.join(self.image_dir, subdir)
            if not os.path.isdir(dir_path):
                continue
            for fname in os.listdir(dir_path):
                if fname.endswith(".nrrd"):
                    image_id = fname.replace(".nrrd", "")
                    index[image_id] = os.path.join(dir_path, fname)
        return index

    def _load_mapping(self, path: str) -> List[CTDataPoint]:
        """Load a JSON mapping file and build CTDataPoint objects."""
        with open(path, "r", encoding="utf-8") as f:
            mapping = json.load(f)

        datapoints = []
        for image_id, conclusion in mapping.items():
            if image_id not in self._image_paths:
                print(f"[WARNING] Image not found for ID: {image_id}")
                continue
            datapoints.append(CTDataPoint(
                image_id=image_id,
                image_path=self._image_paths[image_id],
                conclusion=conclusion,
            ))
        return datapoints

    def get_train_data(self) -> List[CTDataPoint]:
        """Return all training CTDataPoints (train + val combined)."""
        if not self.train_mapping_path:
            return []
        return self._load_mapping(self.train_mapping_path)

    def get_test_data(self) -> List[CTDataPoint]:
        """Return all test CTDataPoints."""
        if not self.test_mapping_path:
            return []
        return self._load_mapping(self.test_mapping_path)
