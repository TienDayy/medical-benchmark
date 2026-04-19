"""
Run KG Pattern B inference on a single image.

Usage:
  # With old triple-based KG:
  python run_single.py \
      --image_path ../ent_images/13045887_230424151022904831_121_image02.png \
      --organ ear --classification ear-right \
      --kg_path ./kg_data/ent_kg.json

  # With graphify graph:
  python run_single.py \
      --image_path ../ent_images/13045887_230424151022904831_121_image02.png \
      --organ ear --classification ear-right \
      --kg_path ../Thesis_Truncated_Books/ENT_books/graphify-out/graph.json \
      --kg_type graphify
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader.dataset import DataPoint
from models.medgemma import MedGemmaInference
from baselines.knowledge_graph import KGInference
from baselines.knowledge_graph.kg_retriever import KGRetriever
from baselines.knowledge_graph.graphify_kg_retriever import GraphifyKGRetriever


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument("--organ", type=str, required=True)
    parser.add_argument("--classification", type=str, required=True)
    parser.add_argument("--kg_path", type=str, required=True)
    parser.add_argument("--kg_type", type=str, default="triples", choices=["triples", "graphify"])
    parser.add_argument("--kg_mode", type=str, default="pattern_b")
    parser.add_argument("--model_path", type=str, default="google/medgemma-4b-it")
    parser.add_argument("--top_k", type=int, default=15)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    # Load model
    model = MedGemmaInference(model_path=args.model_path, device=args.device)

    # Load KG retriever
    if args.kg_type == "graphify":
        retriever = GraphifyKGRetriever(graph_json_path=args.kg_path)
    else:
        retriever = KGRetriever(kg_path=args.kg_path)

    # Build method
    method = KGInference(model=model, retriever=retriever, kg_mode=args.kg_mode, top_k=args.top_k)

    # Create data point
    dp = DataPoint(
        image_path=args.image_path,
        classification=args.classification,
        organ=args.organ,
        abnormality_type="unknown",
        description="",
        description_en="",
    )

    # Run inference
    prediction = method.inference(dp)
    print(prediction)


if __name__ == "__main__":
    main()
