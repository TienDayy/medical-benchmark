"""
ENT Benchmark - Main entry point.

Usage examples:

  # Direct Inference with MedGemma
  python main.py \
      --method direct \
      --model_path google/medgemma-4b-it \
      --dataset_dir ../dataset \
      --image_dir ../ent_images \
      --split_dir ../splitted_data_id \
      --output_csv results_direct.csv

  # LoRA Fine-tuned Inference
  python main.py \
      --method lora \
      --model_path Qwen/Qwen2.5-VL-7B-Instruct \
      --adapter_path ./lora_adapter \
      --dataset_dir ../dataset \
      --image_dir ../ent_images \
      --split_dir ../splitted_data_id

  # RAG Retrieval
  python main.py \
      --method rag \
      --model_path Qwen/Qwen2.5-VL-7B-Instruct \
      --index_path ./faiss_index \
      --dataset_dir ../dataset \
      --image_dir ../ent_images \
      --split_dir ../splitted_data_id

  # Knowledge Graph
  python main.py \
      --method kg \
      --model_path Qwen/Qwen2.5-VL-7B-Instruct \
      --kg_path ./ent_kg.json \
      --dataset_dir ../dataset \
      --image_dir ../ent_images \
      --split_dir ../splitted_data_id
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader.dataset import ENTDataset
from models.medgemma import MedGemmaInference
from baselines.direct_inference import DirectInference
from baselines.finetune_lora import FinetuneLoRA
from baselines.rag_retrieval import RAGInference
from baselines.rag_retrieval.retriever import ImageRetriever
from baselines.knowledge_graph import KGInference
from baselines.knowledge_graph.kg_retriever import KGRetriever
from utils.metrics import compute_metrics
from utils.logger import setup_logger

logger = setup_logger("main")


def build_model(args, adapter_path: str = None):
    """Instantiate the model wrapper based on model_path."""
    # Currently only MedGemma; add elif branches for future models
    return MedGemmaInference(
        model_path=args.model_path,
        adapter_path=adapter_path,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )


def build_method(args):
    """Instantiate the selected baseline method."""
    if args.method == "direct":
        model = build_model(args)
        return DirectInference(
            model=model,
            prompt_mode=args.prompt_mode,
        )
    elif args.method == "lora":
        model = build_model(args, adapter_path=args.adapter_path)
        return FinetuneLoRA(model=model)
    elif args.method == "rag":
        model = build_model(args, adapter_path=args.adapter_path)
        retriever = ImageRetriever(
            index_path=os.path.join(args.index_path, "index.faiss"),
            metadata_path=os.path.join(args.index_path, "metadata.json"),
            embedding_model=args.embedding_model,
            device=args.device,
        )
        return RAGInference(
            model=model,
            retriever=retriever,
            top_k=args.top_k,
        )
    elif args.method == "kg":
        model = build_model(args, adapter_path=args.adapter_path)
        retriever = KGRetriever(kg_path=args.kg_path)
        return KGInference(
            model=model,
            retriever=retriever,
            kg_mode=args.kg_mode,
            top_k=args.top_k,
        )
    elif args.method == "rag_kg_b":
        from baselines.rag_kg import RAGKGPatternBInference
        model = build_model(args, adapter_path=args.adapter_path)
        img_retriever = ImageRetriever(
            index_path=os.path.join(args.index_path, "index.faiss"),
            metadata_path=os.path.join(args.index_path, "metadata.json"),
            embedding_model=args.embedding_model,
            device=args.device,
        )
        kg_retriever = KGRetriever(kg_path=args.kg_path)
        return RAGKGPatternBInference(
            model=model,
            img_retriever=img_retriever,
            kg_retriever=kg_retriever,
            top_k=args.top_k,
            kg_top_k=args.kg_top_k,
        )
    elif args.method == "rag_kg":
        from baselines.rag_kg import RAGKGInference
        model = build_model(args, adapter_path=args.adapter_path)
        img_retriever = ImageRetriever(
            index_path=os.path.join(args.index_path, "index.faiss"),
            metadata_path=os.path.join(args.index_path, "metadata.json"),
            embedding_model=args.embedding_model,
            device=args.device,
        )
        kg_retriever = KGRetriever(kg_path=args.kg_path)
        return RAGKGInference(
            model=model,
            img_retriever=img_retriever,
            kg_retriever=kg_retriever,
            top_k=args.top_k,
            kg_top_k=args.kg_top_k if hasattr(args, 'kg_top_k') else 10,
        )
    else:
        raise ValueError(f"Unknown method: {args.method}")


def run_benchmark(args):
    """Run the full benchmark pipeline: load data -> inference -> evaluate."""
    # 1. Load dataset
    logger.info("Loading dataset...")
    dataset = ENTDataset(
        dataset_dir=args.dataset_dir,
        image_dir=args.image_dir,
        split_dir=args.split_dir,
    )
    test_data = dataset.get_test_data()
    logger.info(f"Loaded {len(test_data)} test samples.")

    # Filter by organ if specified
    if args.organ:
        test_data = [dp for dp in test_data if dp.organ == args.organ]
        logger.info(f"Filtered to {len(test_data)} samples for organ: {args.organ}")

    if len(test_data) == 0:
        logger.error("No test data found. Check your paths.")
        return

    # 2. Build method
    logger.info(f"Initializing method: {args.method}")
    method = build_method(args)

    # 3. Run inference in batches and save each result immediately
    logger.info(f"Running inference (batch_size={args.batch_size})...")
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    predictions = []
    references = []
    filenames = []
    batch_size = args.batch_size
    total = len(test_data)

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch = test_data[start:end]
        logger.info(f"Processing batch {start+1}-{end}/{total}")

        batch_preds = method.batch_inference(batch)

        for dp, pred in zip(batch, batch_preds):
            predictions.append(pred)
            references.append(dp.description_en)
            filenames.append(os.path.basename(dp.image_path))

            # Save per-sample JSON immediately
            if args.output_dir:
                fname = os.path.splitext(os.path.basename(dp.image_path))[0] + ".json"
                result = {
                    "ImagePath": dp.image_path,
                    "Classification": dp.classification,
                    "Organ": dp.organ,
                    "Type": dp.abnormality_type,
                    "GroundTruth": dp.description_en,
                    "Prediction": pred,
                }
                with open(os.path.join(args.output_dir, fname), "w", encoding="utf-8") as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)

    logger.info(f"Inference complete. {len(predictions)} predictions saved.")

    # 5. Evaluate
    logger.info("Computing metrics...")
    results = compute_metrics(
        predictions=predictions,
        references=references,
        output_csv=args.output_csv,
        filenames=filenames,
    )

    # 6. Save metrics report
    if args.output_dir:
        report_path = os.path.join(args.output_dir, "metrics_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Metrics report saved to {report_path}")

    # 7. Print results
    print("\n" + "=" * 40)
    print(f"EVALUATION RESULTS ({len(predictions)} samples)")
    print("=" * 40)
    for metric, value in results.items():
        print(f"{metric:<12}: {value:.4f}")
    print("=" * 40)

    return results


def parse_args():
    parser = argparse.ArgumentParser(description="ENT Benchmark")

    # Method selection
    parser.add_argument("--method", type=str, required=True,
                        choices=["direct", "lora", "rag", "kg", "rag_kg", "rag_kg_b"],
                        help="Baseline method to use")

    # Data paths
    parser.add_argument("--dataset_dir", type=str, required=True,
                        help="Path to dataset directory with JSON annotations")
    parser.add_argument("--image_dir", type=str, required=True,
                        help="Path to ENT images directory")
    parser.add_argument("--split_dir", type=str, required=True,
                        help="Path to train/test split directory")

    # Model config
    parser.add_argument("--model_path", type=str, required=True,
                        help="HuggingFace model ID or local path")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--prompt_mode", type=str, default="detailed",
                        choices=["detailed", "simple"])
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size for parallel inference on GPU")

    # Method-specific args
    parser.add_argument("--adapter_path", type=str, default=None,
                        help="Path to LoRA adapter (for --method lora or rag)")
    parser.add_argument("--index_path", type=str, default=None,
                        help="Path to FAISS index directory (for --method rag)")
    parser.add_argument("--embedding_model", type=str, default="google/medsiglip-448",
                        help="Embedding model for retrieval (for --method rag)")
    parser.add_argument("--top_k", type=int, default=3,
                        help="Number of similar images to retrieve (for --method rag)")
    parser.add_argument("--kg_path", type=str, default=None,
                        help="Path to knowledge graph JSON (for --method kg)")
    parser.add_argument("--kg_mode", type=str, default="pattern_b",
                        choices=["pattern_a", "pattern_b"],
                        help="KG retrieval mode: pattern_a (label lookup) or pattern_b (draft-refine)")
    parser.add_argument("--kg_top_k", type=int, default=10,
                        help="Number of KG triples to retrieve (for --method kg or rag_kg)")

    # Output
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Directory to save per-sample prediction JSONs")
    parser.add_argument("--output_csv", type=str, default=None,
                        help="Path to save per-sample metric CSV")

    # Filter
    parser.add_argument("--organ", type=str, default=None,
                        choices=["ear", "nose", "throat", "vc"],
                        help="Only evaluate on a specific organ")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(args)
