"""
Builds a knowledge graph from ENT medical data and rules.

Usage:
    python -m baselines.knowledge_graph.kg_builder \
        --dataset_dir <dataset_dir> \
        --output_path <kg_output.json>
"""

import argparse
import json

from data_loader.dataset import ENTDataset
from utils.logger import setup_logger

logger = setup_logger(__name__)


def build_knowledge_graph(
    dataset_dir: str,
    image_dir: str,
    split_dir: str,
    output_path: str,
):
    # TODO: Extract entities/relations from descriptions, build graph, save
    pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build ENT knowledge graph")
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--split_dir", type=str, required=True)
    parser.add_argument("--output_path", type=str, default="./ent_kg.json")
    args = parser.parse_args()

    build_knowledge_graph(
        dataset_dir=args.dataset_dir,
        image_dir=args.image_dir,
        split_dir=args.split_dir,
        output_path=args.output_path,
    )
