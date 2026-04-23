"""
Medical Benchmark - Main entry point.

Supports two dataset types:
  - ent: ENT endoscopic images (2D)
  - ct:  CT head & neck volumes (3D NRRD)

Usage examples:

  # ---- ENT dataset ----

  # Direct Inference with MedGemma
  python main.py \
      --dataset ent \
      --method direct \
      --model_path google/medgemma-4b-it \
      --dataset_dir ../dataset \
      --image_dir ../ent_images \
      --split_dir ../splitted_data_id \
      --output_csv results_direct.csv

  # ---- CT dataset (MasHene_65) ----

  # Direct Inference with Med3DVLM
  python main.py \
      --dataset ct \
      --method direct \
      --model_path ./models/Med3DVLM-Qwen-2.5-7B \
      --ct_image_dir ../dataset/CT_dataset \
      --test_mapping ../splitted_data_id/MasHene_65/test_mapping_translated.json \
      --train_mapping ../splitted_data_id/MasHene_65/train_mapping_translated.json \
      --output_dir ./output/ct_direct
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader.dataset import ENTDataset
from data_loader.ct_dataset import CTDataset
from models.medgemma import MedGemmaInference
from baselines.direct_inference import DirectInference

from baselines.finetune_lora import FinetuneLoRA
from baselines.rag_retrieval import RAGInference
from baselines.rag_retrieval.retriever import ImageRetriever
from baselines.knowledge_graph import KGInference
from baselines.knowledge_graph.kg_retriever import KGRetriever
from baselines.knowledge_graph.graphify_kg_retriever import GraphifyKGRetriever
from utils.metrics import compute_metrics
from utils.logger import setup_logger

logger = setup_logger("main")


def _detect_model_type(model_path: str) -> str:
    """Auto-detect the model type from a local checkpoint's config.json."""
    config_path = os.path.join(model_path, "config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = json.load(f)
        mtype = config.get("model_type", "")
        if mtype == "vlm_qwen":
            return "med3dvlm"
        if mtype == "qwen2_5_vl":
            return "lingshu"
        if mtype.startswith("gemma4") or mtype.startswith("gemma_4"):
            return "gemma4"
    lower = model_path.lower()
    if "med3dvlm" in lower:
        return "med3dvlm"
    if "lingshu" in lower:
        return "lingshu"
    # MedGemma 1.5 — must come before generic medgemma since it needs a
    # separate inference path (direct model.generate, not pipeline).
    if "medgemma-1.5" in lower or "medgemma1.5" in lower:
        return "medgemma15"
    # MedGemma family (4b-it, etc.) — check BEFORE gemma-4 because
    # "medgemma-4b-it" contains the substring "gemma-4".
    if "medgemma" in lower:
        return "medgemma"
    # Gemma 4 (E2B/E4B) — multimodal, non-medical base
    if "gemma-4" in lower or "gemma4" in lower:
        return "gemma4"
    return "medgemma"


def build_model(args, adapter_path: str = None):
    """Instantiate the model wrapper based on model_path or --model_type."""
    model_type = getattr(args, "model_type", "auto")
    if model_type == "auto":
        model_type = _detect_model_type(args.model_path)

    if model_type == "med3dvlm":
        from models.med3dvlm import Med3DVLMInference
        return Med3DVLMInference(
            model_path=args.model_path,
            adapter_path=adapter_path,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
        )

    if model_type == "lingshu":
        from models.lingshu import LingshuInference
        return LingshuInference(
            model_path=args.model_path,
            adapter_path=adapter_path,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
        )

    if model_type == "gemma4":
        from models.gemma4 import Gemma4Inference
        return Gemma4Inference(
            model_path=args.model_path,
            adapter_path=adapter_path,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
        )

    if model_type == "medgemma15":
        from models.medgemma15 import MedGemma15Inference
        return MedGemma15Inference(
            model_path=args.model_path,
            adapter_path=adapter_path,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
        )

    return MedGemmaInference(
        model_path=args.model_path,
        adapter_path=adapter_path,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )


def build_method(args):
    """Instantiate the selected baseline method."""
    dataset_type = getattr(args, "dataset", "ent")

    if args.method == "direct":
        model = build_model(args, adapter_path=args.adapter_path)
        ct_retriever = None
        if dataset_type == "ct" and args.index_path:
            from baselines.rag_retrieval.retriever import CTImageRetriever
            ct_retriever = CTImageRetriever(
                index_path=os.path.join(args.index_path, "index.faiss"),
                metadata_path=os.path.join(args.index_path, "metadata.json"),
                encoder_path=args.encoder_path,
                device=args.device,
            )
        return DirectInference(
            model=model,
            prompt_mode=args.prompt_mode,
            dataset_type=dataset_type,
            ct_retriever=ct_retriever,
            top_k=args.top_k,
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
        if args.kg_type == "graphify":
            retriever = GraphifyKGRetriever(graph_json_path=args.kg_path)
        else:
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
        if args.kg_type == "graphify":
            kg_retriever = GraphifyKGRetriever(graph_json_path=args.kg_path)
        else:
            kg_retriever = KGRetriever(kg_path=args.kg_path)
        return RAGKGPatternBInference(
            model=model,
            img_retriever=img_retriever,
            kg_retriever=kg_retriever,
            top_k=args.top_k,
            kg_top_k=args.kg_top_k,
        )
    elif args.method == "kg_ig":
        from baselines.knowledge_graph.kg_image_grounded import (
            KGImageGroundedRetriever, KGImageGroundedInference,
        )
        model = build_model(args, adapter_path=args.adapter_path)
        retriever = KGImageGroundedRetriever(
            kg_path=args.kg_path,
            embedding_model=args.embedding_model,
            device=args.device,
        )
        return KGImageGroundedInference(
            model=model,
            retriever=retriever,
            n_anchors=args.kg_ig_n_anchors,
            top_k=args.kg_top_k if args.kg_top_k else 15,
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
        if args.kg_type == "graphify":
            kg_retriever = GraphifyKGRetriever(graph_json_path=args.kg_path)
        else:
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


def _load_ent_data(args):
    """Load ENT dataset and return (test_data, dataset_type='ent')."""
    dataset = ENTDataset(
        dataset_dir=args.dataset_dir,
        image_dir=args.image_dir,
        split_dir=args.split_dir,
    )
    test_data = dataset.get_test_data()

    if args.organ:
        test_data = [dp for dp in test_data if dp.organ == args.organ]
        logger.info(f"Filtered to {len(test_data)} samples for organ: {args.organ}")

    return test_data


def _load_ct_data(args):
    """Load CT dataset and return test_data."""
    dataset = CTDataset(
        image_dir=args.ct_image_dir,
        test_mapping_path=args.test_mapping,
        train_mapping_path=args.train_mapping,
    )
    return dataset.get_test_data()


def _get_ground_truth(dp, dataset_type):
    """Extract ground truth text from a data point."""
    if dataset_type == "ct":
        return dp.conclusion
    return dp.description_en


def _get_filename(dp, dataset_type):
    """Extract filename from a data point."""
    if dataset_type == "ct":
        return dp.image_id
    return os.path.basename(dp.image_path)


def _save_result_json(dp, pred, output_dir, dataset_type):
    """Save per-sample prediction JSON."""
    if dataset_type == "ct":
        fname = f"{dp.image_id}.json"
        result = {
            "ImageID": dp.image_id,
            "ImagePath": dp.image_path,
            "GroundTruth": dp.conclusion,
            "Prediction": pred,
        }
    else:
        fname = os.path.splitext(os.path.basename(dp.image_path))[0] + ".json"
        result = {
            "ImagePath": dp.image_path,
            "Classification": dp.classification,
            "Organ": dp.organ,
            "Type": dp.abnormality_type,
            "GroundTruth": dp.description_en,
            "Prediction": pred,
        }
    with open(os.path.join(output_dir, fname), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


def run_benchmark(args):
    """Run the full benchmark pipeline: load data -> inference -> evaluate."""
    dataset_type = getattr(args, "dataset", "ent")

    # 1. Load dataset
    logger.info(f"Loading dataset ({dataset_type})...")
    if dataset_type == "ct":
        test_data = _load_ct_data(args)
    else:
        test_data = _load_ent_data(args)
    logger.info(f"Loaded {len(test_data)} test samples.")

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
            references.append(_get_ground_truth(dp, dataset_type))
            filenames.append(_get_filename(dp, dataset_type))

            if args.output_dir:
                _save_result_json(dp, pred, args.output_dir, dataset_type)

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
    parser = argparse.ArgumentParser(description="Medical Benchmark")

    # Dataset selection
    parser.add_argument("--dataset", type=str, default="ent",
                        choices=["ent", "ct"],
                        help="Dataset type: 'ent' for ENT endoscopy, 'ct' for CT head & neck")

    # Method selection
    parser.add_argument("--method", type=str, required=True,
                        choices=["direct", "lora", "rag", "kg", "kg_ig", "rag_kg", "rag_kg_b"],
                        help="Baseline method to use")

    # ENT data paths
    parser.add_argument("--dataset_dir", type=str, default=None,
                        help="Path to dataset directory with JSON annotations (ENT)")
    parser.add_argument("--image_dir", type=str, default=None,
                        help="Path to ENT images directory (ENT)")
    parser.add_argument("--split_dir", type=str, default=None,
                        help="Path to train/test split directory (ENT)")

    # CT data paths
    parser.add_argument("--ct_image_dir", type=str, default=None,
                        help="Path to CT_dataset root (contains train/val/test subdirs)")
    parser.add_argument("--test_mapping", type=str, default=None,
                        help="Path to test_mapping_translated.json (CT)")
    parser.add_argument("--train_mapping", type=str, default=None,
                        help="Path to train_mapping_translated.json (CT)")
    parser.add_argument("--encoder_path", type=str, default=None,
                        help="Path to DCFormer_SigLIP encoder (CT RAG)")

    # Model config
    parser.add_argument("--model_path", type=str, required=True,
                        help="HuggingFace model ID or local path")
    parser.add_argument("--model_type", type=str, default="auto",
                        choices=["auto", "medgemma", "medgemma15", "med3dvlm", "lingshu", "gemma4"],
                        help="Model type. 'auto' detects from config.json or model_path name")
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
    parser.add_argument("--kg_type", type=str, default="triples",
                        choices=["triples", "graphify"],
                        help="KG format: 'triples' for ent_kg.json, 'graphify' for graphify graph.json")
    parser.add_argument("--kg_mode", type=str, default="pattern_b",
                        choices=["pattern_a", "pattern_b"],
                        help="KG retrieval mode: pattern_a (label lookup) or pattern_b (draft-refine)")
    parser.add_argument("--kg_top_k", type=int, default=10,
                        help="Number of KG triples to retrieve (for --method kg or rag_kg)")
    parser.add_argument("--kg_ig_n_anchors", type=int, default=3,
                        help="Number of top-similarity anatomy anchors to walk from (for --method kg_ig)")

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
