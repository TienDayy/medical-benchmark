"""
Step 2: Extract KG triples from textbook markdown using OpenAI GPT-4o-mini.

Features:
- Processes each book chapter by chapter
- Saves progress after each chunk (resumable)
- Outputs triples as JSON

Usage:
    cd medical-benchmark
    python -m baselines.knowledge_graph.extract_triples \
        --input_dir ./kg_data/textbook_md \
        --output_dir ./kg_data/triples \
        --model gpt-4o-mini
"""

import argparse
import json
import os
import re
import sys
import time

from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from utils.logger import setup_logger

logger = setup_logger(__name__)

EXTRACTION_PROMPT = """You are a medical knowledge graph extraction system for ENT (Ear, Nose, Throat) endoscopy.

Extract structured triples from the following medical text. Follow this schema strictly:

NODE TYPES:
- Anatomy: Named anatomical structure (e.g., tympanic membrane, nasal mucosa, vocal cord, epiglottis)
- Finding: Observable clinical state (e.g., intact, thickened, erythematous, edematous, perforated)
- Modifier: Degree, extent, or qualifier (e.g., slightly, severely, bilaterally, diffusely)
- Region: Sub-location or laterality (e.g., posterior quadrant, anterior third, left, right)
- Disease: Named clinical condition (e.g., otitis media, nasal polyp, cholesteatoma)

EDGE TYPES:
- HAS_FINDING: Anatomy -> Finding
- MODIFIED_BY: Finding -> Modifier
- LOCATED_IN: Finding -> Region
- PART_OF: Anatomy -> Anatomy
- SUGGESTIVE_OF: Finding -> Disease
- SITE_OF: Disease -> Anatomy

RULES:
- Only extract triples that are explicitly stated or strongly implied in the text
- Normalize entity names to lowercase
- Use the most specific anatomical term available
- Skip references, author names, figure numbers, and non-clinical content
- Focus on clinical relationships: what findings occur at which anatomy, what findings suggest which diseases

Return a JSON array of triples. Each triple is an object with:
- "head": entity name (lowercase)
- "head_type": one of [Anatomy, Finding, Modifier, Region, Disease]
- "relation": one of [HAS_FINDING, MODIFIED_BY, LOCATED_IN, PART_OF, SUGGESTIVE_OF, SITE_OF]
- "tail": entity name (lowercase)
- "tail_type": one of [Anatomy, Finding, Modifier, Region, Disease]

If no clinical triples can be extracted, return an empty array [].

TEXT:
{text}
"""


def chunk_markdown(text: str, max_chars: int = 4000) -> list[dict]:
    """Split markdown into chunks by heading sections.

    Each chunk is a dict with 'id' (section heading), 'text' (content).
    Chunks larger than max_chars are further split.
    """
    # Split by ## headings
    sections = re.split(r'(?=^## )', text, flags=re.MULTILINE)

    chunks = []
    for section in sections:
        section = section.strip()
        if not section:
            continue

        # Extract heading for ID
        lines = section.split('\n', 1)
        heading = lines[0].strip().replace('#', '').strip()
        if not heading:
            heading = "intro"

        # Clean: remove image tags and empty lines
        clean = re.sub(r'<!-- image -->', '', section)
        clean = re.sub(r'\n{3,}', '\n\n', clean).strip()

        # Skip very short sections (< 100 chars of actual text)
        text_only = re.sub(r'Figure \d+[\.\-].*', '', clean)
        text_only = re.sub(r'#.*', '', text_only).strip()
        if len(text_only) < 100:
            continue

        # Split large sections
        if len(clean) <= max_chars:
            chunks.append({"id": heading, "text": clean})
        else:
            # Split by paragraphs
            paragraphs = clean.split('\n\n')
            current_chunk = ""
            chunk_idx = 0
            for para in paragraphs:
                if len(current_chunk) + len(para) > max_chars and current_chunk:
                    chunks.append({
                        "id": f"{heading}_part{chunk_idx}",
                        "text": current_chunk.strip()
                    })
                    chunk_idx += 1
                    current_chunk = para
                else:
                    current_chunk += "\n\n" + para
            if current_chunk.strip():
                chunks.append({
                    "id": f"{heading}_part{chunk_idx}" if chunk_idx > 0 else heading,
                    "text": current_chunk.strip()
                })

    return chunks


def extract_triples_from_chunk(client: OpenAI, chunk_text: str, model: str) -> list[dict]:
    """Call OpenAI to extract triples from a single chunk."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You extract medical knowledge graph triples. Always respond with valid JSON only."},
            {"role": "user", "content": EXTRACTION_PROMPT.format(text=chunk_text)},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content
    parsed = json.loads(content)

    # Handle both {"triples": [...]} and direct [...]
    if isinstance(parsed, list):
        return parsed
    elif isinstance(parsed, dict):
        for key in ["triples", "results", "data"]:
            if key in parsed and isinstance(parsed[key], list):
                return parsed[key]
    return []


def process_book(
    client: OpenAI,
    book_name: str,
    md_path: str,
    output_dir: str,
    model: str,
):
    """Process a single book: chunk, extract triples, save incrementally."""

    # Output paths
    triples_path = os.path.join(output_dir, f"{book_name}_triples.json")
    progress_path = os.path.join(output_dir, f"{book_name}_progress.json")

    # Load existing progress
    processed_ids = set()
    all_triples = []
    if os.path.exists(progress_path):
        with open(progress_path, "r") as f:
            progress = json.load(f)
        processed_ids = set(progress.get("processed_ids", []))
        logger.info(f"Resuming {book_name}: {len(processed_ids)} chunks already processed")

    if os.path.exists(triples_path):
        with open(triples_path, "r") as f:
            all_triples = json.load(f)

    # Read and chunk
    with open(md_path, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = chunk_markdown(text)
    remaining = [c for c in chunks if c["id"] not in processed_ids]

    logger.info(f"Book: {book_name} | Total chunks: {len(chunks)} | Remaining: {len(remaining)}")

    if not remaining:
        logger.info(f"{book_name}: All chunks already processed. Skipping.")
        return all_triples

    for i, chunk in enumerate(remaining):
        chunk_id = chunk["id"]
        logger.info(f"  [{i+1}/{len(remaining)}] Processing: {chunk_id[:60]}...")

        try:
            triples = extract_triples_from_chunk(client, chunk["text"], model)
            logger.info(f"    Extracted {len(triples)} triples")

            # Tag triples with source
            for t in triples:
                t["source_book"] = book_name
                t["source_section"] = chunk_id

            all_triples.extend(triples)
            processed_ids.add(chunk_id)

            # Save after each chunk
            with open(triples_path, "w", encoding="utf-8") as f:
                json.dump(all_triples, f, ensure_ascii=False, indent=2)

            with open(progress_path, "w") as f:
                json.dump({"processed_ids": list(processed_ids)}, f)

        except Exception as e:
            logger.error(f"    Error on chunk '{chunk_id}': {e}")
            # Save progress so far and continue
            with open(triples_path, "w", encoding="utf-8") as f:
                json.dump(all_triples, f, ensure_ascii=False, indent=2)
            with open(progress_path, "w") as f:
                json.dump({"processed_ids": list(processed_ids)}, f)

            # Rate limit handling
            if "rate" in str(e).lower():
                logger.info("    Rate limited. Waiting 30s...")
                time.sleep(30)
            continue

    logger.info(f"{book_name}: Done. Total triples: {len(all_triples)}")
    return all_triples


def main():
    parser = argparse.ArgumentParser(description="Extract KG triples from textbook markdown")
    parser.add_argument("--input_dir", type=str, default="./kg_data/textbook_md",
                        help="Directory containing textbook markdown files")
    parser.add_argument("--output_dir", type=str, default="./kg_data/triples",
                        help="Directory to save extracted triples")
    parser.add_argument("--model", type=str, default="gpt-4o-mini",
                        help="OpenAI model to use for extraction")
    parser.add_argument("--book", type=str, default=None,
                        help="Process only this book (e.g., 'ear'). If not set, process all.")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY not found. Set it in .env or environment.")
        return

    client = OpenAI(api_key=api_key)
    os.makedirs(args.output_dir, exist_ok=True)

    # Find markdown files
    if args.book:
        md_files = [os.path.join(args.input_dir, f"{args.book}.md")]
    else:
        md_files = sorted([
            os.path.join(args.input_dir, f)
            for f in os.listdir(args.input_dir)
            if f.endswith(".md")
        ])

    all_triples = []
    for md_path in md_files:
        if not os.path.exists(md_path):
            logger.error(f"File not found: {md_path}")
            continue

        book_name = os.path.splitext(os.path.basename(md_path))[0]
        triples = process_book(client, book_name, md_path, args.output_dir, args.model)
        all_triples.extend(triples)

    # Save combined output
    combined_path = os.path.join(args.output_dir, "all_textbook_triples.json")
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(all_triples, f, ensure_ascii=False, indent=2)

    logger.info(f"Combined: {len(all_triples)} triples saved to {combined_path}")


if __name__ == "__main__":
    main()
