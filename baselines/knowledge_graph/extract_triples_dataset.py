"""
Step 3: Extract KG triples from training set descriptions using OpenAI GPT-4o-mini.

Processes descriptions in batches, saves progress after each batch (resumable).

Usage:
    cd medical-benchmark
    python -m baselines.knowledge_graph.extract_triples_dataset \
        --dataset_dir ../dataset \
        --split_dir ../splitted_data_id \
        --output_dir ./kg_data/triples \
        --model gpt-4o-mini \
        --batch_size 20
"""

import argparse
import json
import os
import sys
import time

from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from data_loader.dataset import ENTDataset
from utils.logger import setup_logger

logger = setup_logger(__name__)

EXTRACTION_PROMPT = """You are a medical knowledge graph extraction system for ENT (Ear, Nose, Throat) endoscopy.

Extract structured triples from these ENT endoscopic image descriptions. Follow this schema strictly:

NODE TYPES:
- Anatomy: Named anatomical structure (e.g., tympanic membrane, nasal mucosa, vocal cord, epiglottis, arytenoid cartilages, cone of light)
- Finding: Observable clinical state (e.g., intact, thickened, erythematous, edematous, perforated, not visualized)
- Modifier: Degree, extent, or qualifier (e.g., slightly, severely, bilaterally, diffusely)
- Region: Sub-location or laterality (e.g., posterior quadrant, anterior third, inferior, posteriorly)
- Disease: Named clinical condition (e.g., otitis media, nasal polyp, cholesteatoma)
- Normality: Binary status (normal, abnormal)

EDGE TYPES:
- HAS_FINDING: Anatomy -> Finding
- MODIFIED_BY: Finding -> Modifier
- LOCATED_IN: Finding -> Region
- PART_OF: Anatomy -> Anatomy
- SUGGESTIVE_OF: Finding -> Disease
- SITE_OF: Disease -> Anatomy
- HAS_STATUS: Anatomy -> Normality

RULES:
- Extract ALL anatomy-finding relationships from each description
- Normalize entity names to lowercase
- For "normal" descriptions, extract: (organ_anatomy) -[HAS_STATUS]-> (normal)
- Each line in a description is typically one finding about one anatomical structure

Return a JSON object with key "triples" containing an array. Each triple has:
- "head", "head_type", "relation", "tail", "tail_type"

DESCRIPTIONS (with organ and classification):
{descriptions}
"""


def format_descriptions_batch(data_points: list) -> str:
    """Format a batch of data points for the extraction prompt."""
    lines = []
    for i, dp in enumerate(data_points):
        lines.append(f"[{i+1}] organ={dp.organ}, classification={dp.classification}, type={dp.abnormality_type}")
        lines.append(f"    \"{dp.description_en}\"")
        lines.append("")
    return "\n".join(lines)


def extract_triples_batch(client: OpenAI, data_points: list, model: str) -> list[dict]:
    """Extract triples from a batch of descriptions."""
    desc_text = format_descriptions_batch(data_points)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You extract medical knowledge graph triples from ENT endoscopic descriptions. Always respond with valid JSON only."},
            {"role": "user", "content": EXTRACTION_PROMPT.format(descriptions=desc_text)},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content
    parsed = json.loads(content)

    if isinstance(parsed, list):
        return parsed
    elif isinstance(parsed, dict):
        for key in ["triples", "results", "data"]:
            if key in parsed and isinstance(parsed[key], list):
                return parsed[key]
    return []


def main():
    parser = argparse.ArgumentParser(description="Extract KG triples from dataset descriptions")
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--image_dir", type=str, default="../ent_images")
    parser.add_argument("--split_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./kg_data/triples")
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--batch_size", type=int, default=20,
                        help="Number of descriptions per API call")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY not found. Set it in .env or environment.")
        return

    client = OpenAI(api_key=api_key)
    os.makedirs(args.output_dir, exist_ok=True)

    # Load training data only
    logger.info("Loading training data...")
    dataset = ENTDataset(
        dataset_dir=args.dataset_dir,
        image_dir=args.image_dir,
        split_dir=args.split_dir,
    )
    train_data = dataset.get_train_data()
    logger.info(f"Total training samples: {len(train_data)}")

    # Output paths
    triples_path = os.path.join(args.output_dir, "dataset_triples.json")
    progress_path = os.path.join(args.output_dir, "dataset_progress.json")

    # Load existing progress
    processed_batches = set()
    all_triples = []
    if os.path.exists(progress_path):
        with open(progress_path, "r") as f:
            progress = json.load(f)
        processed_batches = set(progress.get("processed_batches", []))
        logger.info(f"Resuming: {len(processed_batches)} batches already processed")

    if os.path.exists(triples_path):
        with open(triples_path, "r") as f:
            all_triples = json.load(f)

    # Process in batches
    total_batches = (len(train_data) + args.batch_size - 1) // args.batch_size
    remaining = 0

    for batch_idx in range(total_batches):
        batch_id = str(batch_idx)
        if batch_id in processed_batches:
            continue

        remaining += 1
        start = batch_idx * args.batch_size
        end = min(start + args.batch_size, len(train_data))
        batch = train_data[start:end]

        logger.info(f"Batch {batch_idx+1}/{total_batches} (samples {start+1}-{end})...")

        try:
            triples = extract_triples_batch(client, batch, args.model)
            logger.info(f"  Extracted {len(triples)} triples")

            # Tag with source
            for t in triples:
                t["source"] = "dataset"
                t["source_batch"] = batch_idx

            all_triples.extend(triples)
            processed_batches.add(batch_id)

            # Save after each batch
            with open(triples_path, "w", encoding="utf-8") as f:
                json.dump(all_triples, f, ensure_ascii=False, indent=2)
            with open(progress_path, "w") as f:
                json.dump({"processed_batches": list(processed_batches)}, f)

        except Exception as e:
            logger.error(f"  Error on batch {batch_idx}: {e}")
            # Save progress
            with open(triples_path, "w", encoding="utf-8") as f:
                json.dump(all_triples, f, ensure_ascii=False, indent=2)
            with open(progress_path, "w") as f:
                json.dump({"processed_batches": list(processed_batches)}, f)

            if "rate" in str(e).lower():
                logger.info("  Rate limited. Waiting 30s...")
                time.sleep(30)
            continue

    logger.info(f"Done. Total dataset triples: {len(all_triples)}")
    logger.info(f"Saved to {triples_path}")


if __name__ == "__main__":
    main()
