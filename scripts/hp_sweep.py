"""
Unified HP sweep driver for CT (ct) and ENT (ent) datasets.

Pipeline per HP config:
  1. Train LoRA with the HP (train-and-val on train split)
  2. Parse best val_loss from the training log (load_best_model_at_end
     guarantees the saved adapter corresponds to this epoch)
  3. Run inference on test with the saved adapter
  4. Append training + test metrics to a sweep CSV

Crucially: test is used ONLY for the final row of the CSV.
HP selection (which you do offline by reading the CSV) must go by
best_val_loss, not test metrics.

Example — AbsHeNe RAG-fine-tune sweep:
  python scripts/hp_sweep.py \
      --dataset ct \
      --model_path /path/to/Med3DVLM-Qwen-2.5-7B \
      --ct_image_dir /path/to/abshene_ct_dataset \
      --train_mapping .../train_mapping.json \
      --test_mapping .../test_mapping.json \
      --use_rag --index_path ./output/abshene_faiss_index \
      --encoder_path /path/to/DCFormer_SigLIP \
      --top_k 3 \
      --output_root ./output/abshene_sweep_rag \
      --results_csv ./output/abshene_sweep_rag.csv \
      --configs "r=4,dropout=0.1,lr=1e-5;r=8,dropout=0.2,lr=1e-5;r=4,dropout=0.2,lr=5e-6" \
      --num_epochs 10 \
      --val_ratio 0.125 \
      --seeds 42

Example — ENT LoRA sweep:
  python scripts/hp_sweep.py \
      --dataset ent \
      --model_path google/medgemma-4b-it \
      --dataset_dir /path/to/ent_dataset \
      --image_dir /path/to/ent_images \
      --split_dir /path/to/splitted_data_id \
      --output_root ./output/ent_sweep_lora \
      --results_csv ./output/ent_sweep_lora.csv \
      --configs "r=8,dropout=0.05,lr=2e-4;r=16,dropout=0.1,lr=1e-4;r=32,dropout=0.1,lr=5e-5" \
      --num_epochs 3 --batch_size 4 --gradient_accumulation_steps 4 \
      --val_ratio 0.1 --seeds 42
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path


# ------------------------------------------------------------------ #
#  Parsing
# ------------------------------------------------------------------ #

def parse_configs(spec: str) -> list:
    """Parse 'r=4,dropout=0.1,lr=1e-5;r=8,...' into a list of dicts."""
    configs = []
    for chunk in spec.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        cfg = {}
        for kv in chunk.split(","):
            k, v = kv.strip().split("=")
            cfg[k.strip()] = v.strip()
        configs.append(cfg)
    return configs


def config_tag(cfg: dict, seed: int) -> str:
    parts = []
    for k in ("r", "alpha", "dropout", "lr"):
        if k in cfg:
            parts.append(f"{k}{cfg[k]}")
    parts.append(f"s{seed}")
    return "_".join(parts).replace(".", "p")


def extract_best_val_loss(train_log_path: str) -> tuple:
    """Return (best_val_loss, best_epoch) or (None, None)."""
    best, best_epoch = None, None
    if not os.path.exists(train_log_path):
        return best, best_epoch
    with open(train_log_path) as f:
        for line in f:
            m = re.search(r"'eval_loss':\s*'?([\d.]+)'?.*'epoch':\s*'?([\d.]+)'?", line)
            if m:
                v = float(m.group(1))
                e = float(m.group(2))
                if best is None or v < best:
                    best, best_epoch = v, e
    return best, best_epoch


# ------------------------------------------------------------------ #
#  Subprocess helper
# ------------------------------------------------------------------ #

def run_cmd(cmd: list, log_path: str, cwd: str) -> int:
    """Run command, tee output to log_path, return exit code."""
    print(f"\n[sweep] $ {' '.join(cmd)}\n", flush=True)
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, cwd=cwd,
        )
        for line in proc.stdout:
            logf.write(line)
            logf.flush()
            # Echo summary lines so the user sees progress
            if any(k in line for k in ("eval_loss", "train_loss",
                                       "Train:", "Val:", "trainable params",
                                       "EVALUATION RESULTS", "bleu", "ERROR")):
                print("    " + line.rstrip(), flush=True)
        proc.wait()
    return proc.returncode


# ------------------------------------------------------------------ #
#  Main
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser()

    # Dataset
    parser.add_argument("--dataset", type=str, required=True, choices=["ct", "ent"])

    # Shared model / output args
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--model_type", type=str, default="auto")
    parser.add_argument("--output_root", type=str, required=True,
                        help="Where adapters and inference dirs are stored")
    parser.add_argument("--results_csv", type=str, required=True,
                        help="CSV where one row per (config, seed) is appended")

    # CT-specific
    parser.add_argument("--ct_image_dir", type=str, default=None)
    parser.add_argument("--train_mapping", type=str, default=None)
    parser.add_argument("--test_mapping", type=str, default=None)

    # ENT-specific
    parser.add_argument("--dataset_dir", type=str, default=None)
    parser.add_argument("--image_dir", type=str, default=None)
    parser.add_argument("--split_dir", type=str, default=None)

    # RAG
    parser.add_argument("--use_rag", action="store_true")
    parser.add_argument("--index_path", type=str, default=None)
    parser.add_argument("--encoder_path", type=str, default=None,
                        help="DCFormer_SigLIP for CT, MedSigLIP for ENT")
    parser.add_argument("--top_k", type=int, default=3)

    # Training schedule
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--val_ratio", type=float, default=0.125)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)

    # Sweep spec
    parser.add_argument("--configs", type=str, required=True,
                        help="Semicolon-separated HP cells, e.g. "
                             "'r=4,dropout=0.1,lr=1e-5;r=8,dropout=0.2,lr=1e-5'")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])

    # Misc
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip configs whose adapter dir already exists")

    args = parser.parse_args()

    # Validate dataset-specific args
    if args.dataset == "ct":
        if not (args.ct_image_dir and args.train_mapping and args.test_mapping):
            parser.error("--dataset ct requires --ct_image_dir, --train_mapping, --test_mapping")
    else:
        if not (args.dataset_dir and args.image_dir and args.split_dir):
            parser.error("--dataset ent requires --dataset_dir, --image_dir, --split_dir")

    os.makedirs(args.output_root, exist_ok=True)
    os.makedirs(os.path.dirname(args.results_csv) or ".", exist_ok=True)

    repo_root = str(Path(__file__).resolve().parent.parent)
    configs = parse_configs(args.configs)

    # Initialize CSV header
    fieldnames = [
        "dataset", "use_rag", "config", "seed",
        "lora_r", "lora_alpha", "lora_dropout", "learning_rate",
        "num_epochs", "best_val_loss", "best_epoch",
        "test_bleu", "test_rouge1", "test_meteor", "test_bert_f1",
        "adapter_dir", "infer_dir",
    ]
    if not os.path.exists(args.results_csv):
        with open(args.results_csv, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    total_cells = len(configs) * len(args.seeds)
    cell_idx = 0

    for cfg in configs:
        lora_r = int(cfg.get("r", 8))
        lora_alpha = int(cfg.get("alpha", 2 * lora_r))
        dropout = float(cfg.get("dropout", 0.1))
        lr_str = cfg.get("lr", "1e-5")
        lr = float(lr_str)

        for seed in args.seeds:
            cell_idx += 1
            tag = config_tag({"r": lora_r, "alpha": lora_alpha,
                              "dropout": dropout, "lr": lr_str}, seed)
            adapter_dir = os.path.join(args.output_root, f"adapter_{tag}")
            infer_dir = os.path.join(args.output_root, f"infer_{tag}")
            train_log = os.path.join(args.output_root, f"train_{tag}.log")
            infer_log = os.path.join(args.output_root, f"infer_{tag}.log")

            print(f"\n===== [{cell_idx}/{total_cells}] config={tag} =====", flush=True)

            if args.skip_existing and os.path.exists(os.path.join(infer_dir, "metrics_report.json")):
                print(f"    [skip] {tag} already has metrics_report.json")
                continue

            # -------- train --------
            train_cmd = [
                args.python, "-m", "baselines.finetune_lora.train",
                "--dataset", args.dataset,
                "--model_path", args.model_path,
                "--model_type", args.model_type,
                "--output_dir", adapter_dir,
                "--lora_r", str(lora_r),
                "--lora_alpha", str(lora_alpha),
                "--lora_dropout", str(dropout),
                "--learning_rate", str(lr),
                "--num_epochs", str(args.num_epochs),
                "--batch_size", str(args.batch_size),
                "--gradient_accumulation_steps", str(args.gradient_accumulation_steps),
                "--warmup_ratio", str(args.warmup_ratio),
                "--val_ratio", str(args.val_ratio),
                "--seed", str(seed),
                "--report_to", "none",
            ]
            if args.gradient_checkpointing:
                train_cmd.append("--gradient_checkpointing")
            if args.dataset == "ct":
                train_cmd += [
                    "--ct_image_dir", args.ct_image_dir,
                    "--train_mapping", args.train_mapping,
                ]
            else:
                train_cmd += [
                    "--dataset_dir", args.dataset_dir,
                    "--image_dir", args.image_dir,
                    "--split_dir", args.split_dir,
                ]
            if args.use_rag:
                train_cmd += [
                    "--use_rag",
                    "--index_path", args.index_path,
                    "--top_k", str(args.top_k),
                ]
                if args.encoder_path:
                    train_cmd += ["--encoder_path", args.encoder_path]

            rc = run_cmd(train_cmd, train_log, cwd=repo_root)
            if rc != 0:
                print(f"    [train fail] rc={rc}, skipping inference", flush=True)
                continue

            best_val, best_epoch = extract_best_val_loss(train_log)
            print(f"    best_val_loss={best_val} @ epoch={best_epoch}", flush=True)

            # -------- inference --------
            infer_cmd = [
                args.python, "main.py",
                "--dataset", args.dataset,
                "--method", "direct",
                "--model_path", args.model_path,
                "--model_type", args.model_type,
                "--adapter_path", adapter_dir,
                "--output_dir", infer_dir,
                "--output_csv", os.path.join(infer_dir, "results.csv"),
            ]
            if args.dataset == "ct":
                infer_cmd += [
                    "--ct_image_dir", args.ct_image_dir,
                    "--test_mapping", args.test_mapping,
                    "--train_mapping", args.train_mapping,
                ]
            else:
                infer_cmd += [
                    "--dataset_dir", args.dataset_dir,
                    "--image_dir", args.image_dir,
                    "--split_dir", args.split_dir,
                ]
            if args.use_rag:
                infer_cmd += [
                    "--index_path", args.index_path,
                    "--top_k", str(args.top_k),
                ]
                if args.encoder_path:
                    infer_cmd += ["--encoder_path", args.encoder_path]

            rc = run_cmd(infer_cmd, infer_log, cwd=repo_root)
            metrics = {"bleu": None, "rouge1": None, "meteor": None, "bert_f1": None}
            report = os.path.join(infer_dir, "metrics_report.json")
            if rc == 0 and os.path.exists(report):
                with open(report) as f:
                    metrics = json.load(f)

            # -------- append to CSV --------
            with open(args.results_csv, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writerow({
                    "dataset": args.dataset,
                    "use_rag": int(bool(args.use_rag)),
                    "config": tag,
                    "seed": seed,
                    "lora_r": lora_r,
                    "lora_alpha": lora_alpha,
                    "lora_dropout": dropout,
                    "learning_rate": lr,
                    "num_epochs": args.num_epochs,
                    "best_val_loss": best_val,
                    "best_epoch": best_epoch,
                    "test_bleu": metrics.get("bleu"),
                    "test_rouge1": metrics.get("rouge1"),
                    "test_meteor": metrics.get("meteor"),
                    "test_bert_f1": metrics.get("bert_f1"),
                    "adapter_dir": adapter_dir,
                    "infer_dir": infer_dir,
                })

    print(f"\n[sweep] Done. Results CSV: {args.results_csv}", flush=True)


if __name__ == "__main__":
    main()
