"""
Evaluation metrics for ENT benchmark.
Uses the HuggingFace `evaluate` library (same as eval_metric.py).
Metrics: BLEU-1, ROUGE-1, METEOR, BERTScore-F1.
"""

import evaluate
import csv
import os
from tqdm import tqdm


def load_metrics():
    """Load all metric objects from HuggingFace evaluate."""
    bleu = evaluate.load("bleu")
    bertscore = evaluate.load("bertscore")
    meteor = evaluate.load("meteor")
    rouge = evaluate.load("rouge")
    return bleu, bertscore, meteor, rouge


def postprocess_text(preds, labels):
    """Clean text before feeding to metrics."""
    preds = [pred.strip().replace("\r", " ").replace("\n", " ") for pred in preds]
    labels = [[label.strip().replace("\r", " ").replace("\n", " ")] for label in labels]
    return preds, labels


def compute_metrics(
    predictions: list[str],
    references: list[str],
    output_csv: str = None,
    filenames: list[str] = None,
) -> dict:
    """
    Compute all metrics (BLEU-1, ROUGE-1, METEOR, BERTScore-F1) per sample,
    then return averaged scores.

    Args:
        predictions: List of generated descriptions.
        references: List of ground truth descriptions.
        output_csv: Optional path to save per-sample results as CSV.
        filenames: Optional list of filenames for CSV output.

    Returns:
        Dict with averaged metric scores.
    """
    assert len(predictions) == len(references), \
        "predictions and references must have the same length"

    bleu, bertscore, meteor, rouge = load_metrics()

    scores = {"BLEU": [], "ROUGE1": [], "METEOR": [], "BERT_F1": []}

    csv_writer = None
    csv_file = None
    if output_csv:
        csv_file = open(output_csv, "w", encoding="utf-8", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "Filename", "Prediction", "GroundTruth",
            "BLEU", "ROUGE1", "METEOR", "BERT_F1",
        ])

    for i, (pred, ref) in enumerate(tqdm(
        zip(predictions, references), total=len(predictions), desc="Computing metrics"
    )):
        processed_preds, processed_labels = postprocess_text([pred], [ref])

        if not pred.strip():
            res_bleu = {"bleu": 0.0}
            res_rouge = {"rouge1": 0.0}
            res_meteor = {"meteor": 0.0}
            bert_f1 = 0.0
        else:
            res_bleu = bleu.compute(
                predictions=processed_preds,
                references=processed_labels,
                max_order=1,
            )
            res_rouge = rouge.compute(
                predictions=processed_preds,
                references=processed_labels,
                rouge_types=["rouge1"],
            )
            res_meteor = meteor.compute(
                predictions=processed_preds,
                references=processed_labels,
            )
            res_bert = bertscore.compute(
                predictions=processed_preds,
                references=processed_labels,
                lang="en",
            )
            bert_f1 = sum(res_bert["f1"]) / len(res_bert["f1"])

        scores["BLEU"].append(res_bleu["bleu"])
        scores["ROUGE1"].append(res_rouge["rouge1"])
        scores["METEOR"].append(res_meteor["meteor"])
        scores["BERT_F1"].append(bert_f1)

        if csv_writer:
            fname = filenames[i] if filenames else f"sample_{i}"
            csv_writer.writerow([
                fname, pred, ref,
                f"{res_bleu['bleu']:.4f}",
                f"{res_rouge['rouge1']:.4f}",
                f"{res_meteor['meteor']:.4f}",
                f"{bert_f1:.4f}",
            ])

    if csv_file:
        csv_file.close()

    # Average scores
    n = len(predictions)
    results = {}
    for metric, values in scores.items():
        results[metric.lower()] = sum(values) / n if n > 0 else 0.0

    return results
