"""
Retrieve-and-echo baselines for CT (3D) and ENT (2D) datasets.

These ablations isolate the VLM contribution vs. pure retrieval:

  - retrieve_top1   : return the top-1 retrieved training label verbatim
                      (no VLM involvement) — "how much of RAG's gain is
                      just retrieval?"
  - retrieve_random : return a seeded-random training label — lower bound
  - retrieve_oracle : return the training label with highest token-overlap
                      vs. the test ground truth — upper bound

Output format matches main.py:
  <output_dir>/<image_id>.json       # {ImagePath, GroundTruth, Prediction, ...}
  <output_dir>/results.csv            # per-sample metrics
  <output_dir>/metrics_report.json    # aggregated metrics

Examples:

  # CT
  python scripts/retrieve_and_echo.py --dataset ct --mode retrieve_top1 \
      --ct_image_dir ... --test_mapping ... --train_mapping ... \
      --index_path ./output/abshene_faiss_index \
      --encoder_path /path/to/DCFormer_SigLIP \
      --output_dir ./output/abshene_retrieve_top1

  # ENT
  python scripts/retrieve_and_echo.py --dataset ent --mode retrieve_top1 \
      --dataset_dir ../dataset --image_dir ../ent_images --split_dir ../splitted_data_id \
      --index_path ../faiss_index --encoder_path google/medsiglip-448 \
      --output_dir ./output/ent_retrieve_top1
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.metrics import compute_metrics


# ------------------------------------------------------------------ #
#  CT helpers (3D NRRD; DCFormer_SigLIP retriever)
# ------------------------------------------------------------------ #

def _ct_load_data(args):
    from data_loader.ct_dataset import CTDataset
    ds = CTDataset(
        image_dir=args.ct_image_dir,
        test_mapping_path=args.test_mapping,
        train_mapping_path=args.train_mapping,
    )
    return ds.get_test_data(), ds.get_train_data()


def _ct_ground_truth(dp):  return dp.conclusion
def _ct_filename(dp):      return dp.image_id


def _ct_retrieve_top1(test_data, index_path, encoder_path, device, top_k):
    from baselines.rag_retrieval.retriever import CTImageRetriever
    retriever = CTImageRetriever(
        index_path=os.path.join(index_path, "index.faiss"),
        metadata_path=os.path.join(index_path, "metadata.json"),
        encoder_path=encoder_path,
        device=device,
    )
    preds = []
    for dp in test_data:
        retrieved = retriever.retrieve(dp.image_path, top_k=top_k)
        preds.append(retrieved[0]["conclusion"] if retrieved else "")
    return preds


# ------------------------------------------------------------------ #
#  ENT helpers (2D PIL; MedSigLIP retriever)
# ------------------------------------------------------------------ #

def _ent_load_data(args):
    from data_loader.dataset import ENTDataset
    ds = ENTDataset(
        dataset_dir=args.dataset_dir,
        image_dir=args.image_dir,
        split_dir=args.split_dir,
    )
    test = ds.get_test_data()
    train = ds.get_train_data()
    if args.organ:
        test = [dp for dp in test if dp.organ == args.organ]
        train = [dp for dp in train if dp.organ == args.organ]
    return test, train


def _ent_ground_truth(dp):  return dp.description_en
def _ent_filename(dp):      return os.path.splitext(os.path.basename(dp.image_path))[0]


def _ent_retrieve_top1(test_data, index_path, encoder_path, device, top_k):
    from baselines.rag_retrieval.retriever import ImageRetriever
    retriever = ImageRetriever(
        index_path=os.path.join(index_path, "index.faiss"),
        metadata_path=os.path.join(index_path, "metadata.json"),
        embedding_model=encoder_path,
        device=device,
    )
    preds = []
    for dp in test_data:
        retrieved = retriever.retrieve(dp.load_image(), top_k=top_k)
        preds.append(retrieved[0]["description_en"] if retrieved else "")
    return preds


# ------------------------------------------------------------------ #
#  Shared retrieval modes
# ------------------------------------------------------------------ #

def run_random(test_data, train_texts, rng):
    return [rng.choice(train_texts) if train_texts else "" for _ in test_data]


def run_oracle(test_data, train_texts, gt_fn):
    def word_overlap(a, b):
        ta, tb = set(a.lower().split()), set(b.lower().split())
        return len(ta & tb) / max(1, len(ta | tb))
    preds = []
    for dp in test_data:
        gt = gt_fn(dp)
        best = max(train_texts, key=lambda t: word_overlap(gt, t))
        preds.append(best)
    return preds


# ------------------------------------------------------------------ #
#  Main
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="ct", choices=["ct", "ent"])
    parser.add_argument("--mode", type=str, required=True,
                        choices=["retrieve_top1", "retrieve_random", "retrieve_oracle"])
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--top_k", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)

    # CT paths
    parser.add_argument("--ct_image_dir", type=str, default=None)
    parser.add_argument("--test_mapping", type=str, default=None)
    parser.add_argument("--train_mapping", type=str, default=None)

    # ENT paths
    parser.add_argument("--dataset_dir", type=str, default=None)
    parser.add_argument("--image_dir", type=str, default=None)
    parser.add_argument("--split_dir", type=str, default=None)
    parser.add_argument("--organ", type=str, default=None,
                        help="Filter ENT by organ")

    # Retrieval
    parser.add_argument("--index_path", type=str, default=None)
    parser.add_argument("--encoder_path", type=str, default=None,
                        help="DCFormer_SigLIP path (CT) or embedding model ID (ENT)")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.dataset == "ct":
        if not (args.ct_image_dir and args.test_mapping and args.train_mapping):
            parser.error("CT requires --ct_image_dir, --test_mapping, --train_mapping")
        test_data, train_data = _ct_load_data(args)
        gt_fn = _ct_ground_truth
        name_fn = _ct_filename
        top1_fn = _ct_retrieve_top1
    else:
        if not (args.dataset_dir and args.image_dir and args.split_dir):
            parser.error("ENT requires --dataset_dir, --image_dir, --split_dir")
        test_data, train_data = _ent_load_data(args)
        gt_fn = _ent_ground_truth
        name_fn = _ent_filename
        top1_fn = _ent_retrieve_top1

    print(f"Dataset: {args.dataset}  Test: {len(test_data)}  Train: {len(train_data)}")

    if args.mode == "retrieve_top1":
        if not (args.index_path and args.encoder_path):
            parser.error("retrieve_top1 requires --index_path and --encoder_path")
        preds = top1_fn(test_data, args.index_path, args.encoder_path, args.device, args.top_k)
    elif args.mode == "retrieve_random":
        rng = random.Random(args.seed)
        train_texts = [gt_fn(dp) for dp in train_data]
        preds = run_random(test_data, train_texts, rng)
    else:  # retrieve_oracle
        train_texts = [gt_fn(dp) for dp in train_data]
        preds = run_oracle(test_data, train_texts, gt_fn)

    refs = [gt_fn(dp) for dp in test_data]
    filenames = [name_fn(dp) for dp in test_data]

    # Save per-sample JSONs
    for dp, pred in zip(test_data, preds):
        name = name_fn(dp)
        image_path = dp.image_path
        with open(os.path.join(args.output_dir, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump({
                "ImageID": name,
                "ImagePath": image_path,
                "GroundTruth": gt_fn(dp),
                "Prediction": pred,
            }, f, ensure_ascii=False, indent=2)

    csv_path = os.path.join(args.output_dir, "results.csv")
    results = compute_metrics(preds, refs, output_csv=csv_path, filenames=filenames)

    with open(os.path.join(args.output_dir, "metrics_report.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n==== Results ({}/{}) ====".format(args.dataset, args.mode))
    for k, v in results.items():
        print(f"  {k:<10}: {v:.4f}")


if __name__ == "__main__":
    main()
