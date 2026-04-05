"""
Step 4 & 5: Merge textbook + dataset triples, resolve entities, build final KG.

Usage:
    cd medical-benchmark
    python -m baselines.knowledge_graph.build_kg \
        --triples_dir ./kg_data/triples \
        --output_path ./kg_data/ent_kg.json
"""

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from utils.logger import setup_logger

logger = setup_logger(__name__)

# Manual synonym map for ENT-specific entity normalization
SYNONYM_MAP = {
    # Anatomy
    "tm": "tympanic membrane",
    "tym panic membrane": "tympanic membrane",
    "ear drum": "tympanic membrane",
    "eardrum": "tympanic membrane",
    "arytenoids": "arytenoid cartilages",
    "arytenoid": "arytenoid cartilages",
    "arytenoid cartilage": "arytenoid cartilages",
    "vf": "vocal fold",
    "vocal folds": "vocal fold",
    "vocal cords": "vocal cord",
    "vocal cord": "vocal cord",
    "eac": "external auditory canal",
    "ear canal": "external auditory canal",
    "col": "cone of light",
    "it": "inferior turbinate",
    "mt": "middle turbinate",
    "st": "superior turbinate",
    "np": "nasopharynx",

    # Findings - normalize adjective <-> noun forms
    "erythematous": "erythema",
    "edematous": "edema",
    "congested": "congestion",
    "thickening": "thickened",
    "perforation": "perforated",
    "retraction": "retracted",
    "ulcerated": "ulceration",
    "inflamed": "inflammation",
    "swollen": "swelling",
    "hypertrophied": "hypertrophy",
    "hypertrophic": "hypertrophy",
    "stenotic": "stenosis",
    "deviated": "deviation",
    "obstructed": "obstruction",
    "obstructing": "obstruction",
    "narrowed": "narrowing",
    "enlarged": "enlargement",
    "pale": "pallor",
    "opaque": "opacity",
}

# Organ keyword mapping for tagging triples with organ
ORGAN_ANATOMY_MAP = {
    "ear": [
        "tympanic membrane", "external auditory canal", "cone of light",
        "malleus", "handle of the malleus", "incus", "stapes",
        "middle ear", "inner ear", "mastoid", "pars flaccida", "pars tensa",
        "umbo", "annulus", "epitympanum", "mesotympanum", "hypotympanum",
        "eustachian tube", "round window", "oval window",
    ],
    "nose": [
        "nasal mucosa", "septum", "nasal septum", "inferior turbinate",
        "middle turbinate", "superior turbinate", "uncinate process",
        "ethmoid bulla", "middle meatus", "inferior meatus", "superior meatus",
        "nasopharynx", "adenoid", "sphenoid", "maxillary sinus",
        "ethmoid sinus", "frontal sinus", "nasal valve", "choana",
        "nasal cavity", "nasal passage", "olfactory cleft",
    ],
    "throat": [
        "oropharynx", "tonsil", "tonsillar", "palate", "soft palate",
        "uvula", "pharyngeal wall", "posterior wall",
        "base of tongue", "lingual tonsil", "vallecula",
    ],
    "vc": [
        "vocal cord", "vocal fold", "arytenoid cartilages", "epiglottis",
        "larynx", "laryngeal", "glottis", "glottic", "subglottis",
        "supraglottis", "interarytenoid", "posterior commissure",
        "anterior commissure", "ventricular fold", "false vocal fold",
        "pyriform sinus", "cricoid", "thyroid cartilage",
    ],
}


def normalize_entity(name: str) -> str:
    """Normalize an entity name."""
    name = name.strip().lower()
    # Remove trailing/leading punctuation
    name = re.sub(r'^["\'\s]+|["\'\s]+$', '', name)
    # Apply synonym map
    if name in SYNONYM_MAP:
        name = SYNONYM_MAP[name]
    return name


def normalize_type(type_str: str) -> str:
    """Normalize node type to title case."""
    return type_str.strip().capitalize()


def tag_organ(triple: dict) -> str:
    """Tag a triple with its most likely organ based on anatomy entities."""
    entities = [triple["head"].lower(), triple["tail"].lower()]
    for organ, keywords in ORGAN_ANATOMY_MAP.items():
        for kw in keywords:
            for entity in entities:
                if kw in entity or entity in kw:
                    return organ
    return "general"


def deduplicate_triples(triples: list[dict]) -> list[dict]:
    """Remove exact duplicate triples, keeping count."""
    seen = {}
    for t in triples:
        key = (t["head"], t["relation"], t["tail"])
        if key not in seen:
            seen[key] = {
                "head": t["head"],
                "head_type": t["head_type"],
                "relation": t["relation"],
                "tail": t["tail"],
                "tail_type": t["tail_type"],
                "organ": t.get("organ", "general"),
                "sources": [],
                "count": 0,
            }
        seen[key]["count"] += 1
        source = t.get("source_book") or t.get("source", "unknown")
        if source not in seen[key]["sources"]:
            seen[key]["sources"].append(source)

    return list(seen.values())


def validate_triple(t: dict) -> bool:
    """Check if a triple has valid schema."""
    valid_types = {"Anatomy", "Finding", "Modifier", "Region", "Disease", "Normality"}
    valid_relations = {"HAS_FINDING", "MODIFIED_BY", "LOCATED_IN", "PART_OF",
                       "SUGGESTIVE_OF", "SITE_OF", "HAS_STATUS"}

    if t["head_type"] not in valid_types or t["tail_type"] not in valid_types:
        return False
    if t["relation"] not in valid_relations:
        return False
    if not t["head"] or not t["tail"]:
        return False
    if t["head"] == t["tail"]:
        return False
    # Filter out generic/meaningless entities
    if t["head"] in ("disease", "normal", "abnormal") and t["head_type"] == "Finding":
        return False
    if len(t["head"]) < 2 or len(t["tail"]) < 2:
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Build final KG from extracted triples")
    parser.add_argument("--triples_dir", type=str, default="./kg_data/triples")
    parser.add_argument("--output_path", type=str, default="./kg_data/ent_kg.json")
    args = parser.parse_args()

    # Load all triples
    all_triples = []

    # Textbook triples
    textbook_path = os.path.join(args.triples_dir, "all_textbook_triples.json")
    if os.path.exists(textbook_path):
        with open(textbook_path, "r") as f:
            textbook_triples = json.load(f)
        logger.info(f"Loaded {len(textbook_triples)} textbook triples")
        all_triples.extend(textbook_triples)

    # Dataset triples
    dataset_path = os.path.join(args.triples_dir, "dataset_triples.json")
    if os.path.exists(dataset_path):
        with open(dataset_path, "r") as f:
            dataset_triples = json.load(f)
        logger.info(f"Loaded {len(dataset_triples)} dataset triples")
        all_triples.extend(dataset_triples)

    logger.info(f"Total raw triples: {len(all_triples)}")

    # Step 1: Normalize entities and types
    for t in all_triples:
        t["head"] = normalize_entity(t["head"])
        t["tail"] = normalize_entity(t["tail"])
        t["head_type"] = normalize_type(t.get("head_type", ""))
        t["tail_type"] = normalize_type(t.get("tail_type", ""))
        t["relation"] = t.get("relation", "").upper().strip()

    # Step 2: Validate
    valid_triples = [t for t in all_triples if validate_triple(t)]
    logger.info(f"After validation: {len(valid_triples)} triples (removed {len(all_triples) - len(valid_triples)})")

    # Step 3: Tag with organ
    for t in valid_triples:
        t["organ"] = tag_organ(t)

    # Step 4: Deduplicate
    deduped = deduplicate_triples(valid_triples)
    logger.info(f"After deduplication: {len(deduped)} unique triples")

    # Stats
    rel_counts = Counter(t["relation"] for t in deduped)
    organ_counts = Counter(t["organ"] for t in deduped)
    unique_entities = set()
    for t in deduped:
        unique_entities.add((t["head"], t["head_type"]))
        unique_entities.add((t["tail"], t["tail_type"]))

    logger.info(f"Unique entities: {len(unique_entities)}")
    logger.info(f"By relation: {dict(rel_counts.most_common())}")
    logger.info(f"By organ: {dict(organ_counts.most_common())}")

    # Build final KG structure
    kg = {
        "metadata": {
            "total_triples": len(deduped),
            "unique_entities": len(unique_entities),
            "relation_counts": dict(rel_counts),
            "organ_counts": dict(organ_counts),
        },
        "triples": deduped,
    }

    # Save
    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(kg, f, ensure_ascii=False, indent=2)

    logger.info(f"KG saved to {args.output_path}")

    # Print summary
    print("\n" + "=" * 50)
    print("ENT KNOWLEDGE GRAPH - BUILD SUMMARY")
    print("=" * 50)
    print(f"Total unique triples: {len(deduped)}")
    print(f"Unique entities:      {len(unique_entities)}")
    print()
    print("By relation:")
    for r, c in rel_counts.most_common():
        print(f"  {r:<20}: {c}")
    print()
    print("By organ:")
    for o, c in organ_counts.most_common():
        print(f"  {o:<20}: {c}")
    print("=" * 50)


if __name__ == "__main__":
    main()
