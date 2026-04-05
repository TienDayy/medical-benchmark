"""
KG Retriever: Load the ENT knowledge graph and query it at inference time.

Supports two retrieval patterns:
- Pattern A (label lookup): query by organ/classification
- Pattern B (draft-refine): extract entities from VLM draft, query by entity
"""

import json
import re
from collections import defaultdict

from utils.logger import setup_logger

logger = setup_logger(__name__)


class KGRetriever:
    """Loads ENT KG from JSON and provides query methods."""

    def __init__(self, kg_path: str):
        logger.info(f"Loading KG from {kg_path} ...")
        with open(kg_path, "r", encoding="utf-8") as f:
            kg = json.load(f)

        self.triples = kg["triples"]
        self.metadata = kg["metadata"]
        logger.info(
            f"KG loaded: {self.metadata['total_triples']} triples, "
            f"{self.metadata['unique_entities']} entities"
        )

        # Build indexes for fast lookup
        self._by_organ = defaultdict(list)
        self._by_head = defaultdict(list)
        self._by_tail = defaultdict(list)
        self._entity_names = set()

        for t in self.triples:
            self._by_organ[t["organ"]].append(t)
            self._by_head[t["head"]].append(t)
            self._by_tail[t["tail"]].append(t)
            self._entity_names.add(t["head"])
            self._entity_names.add(t["tail"])

        # Sort entity names by length (longest first) for greedy matching
        self._sorted_entities = sorted(self._entity_names, key=len, reverse=True)

    # ------------------------------------------------------------------ #
    #  Pattern A: Label lookup
    # ------------------------------------------------------------------ #

    def retrieve_by_organ(self, organ: str, top_k: int = 15) -> list[dict]:
        """Retrieve top-k triples for an organ, ranked by frequency."""
        organ_triples = self._by_organ.get(organ, [])
        # Also include "general" triples
        general_triples = self._by_organ.get("general", [])

        # Combine and filter to useful relations
        candidates = []
        for t in organ_triples + general_triples:
            if t["relation"] in ("HAS_FINDING", "MODIFIED_BY", "SUGGESTIVE_OF", "SITE_OF"):
                candidates.append(t)

        # Sort by count (most frequent first)
        candidates.sort(key=lambda x: -x["count"])
        return candidates[:top_k]

    # ------------------------------------------------------------------ #
    #  Pattern B: Entity-based retrieval from draft
    # ------------------------------------------------------------------ #

    def extract_entities_from_text(self, text: str) -> list[str]:
        """Extract known KG entities from text using greedy string matching."""
        text_lower = text.lower()
        found = []
        used_spans = []

        for entity in self._sorted_entities:
            # Skip very short entities (< 3 chars) to avoid noise
            if len(entity) < 3:
                continue

            start = text_lower.find(entity)
            if start == -1:
                continue

            end = start + len(entity)
            # Check no overlap with already found entities
            overlaps = any(
                not (end <= us or start >= ue) for us, ue in used_spans
            )
            if not overlaps:
                found.append(entity)
                used_spans.append((start, end))

        return found

    def retrieve_by_entities(
        self, entities: list[str], organ: str = None, top_k: int = 15
    ) -> list[dict]:
        """Retrieve triples related to specific entities.

        For Pattern B: given entities extracted from VLM draft,
        find co-occurring findings, modifiers, and clinical implications.
        """
        candidates = []
        seen_keys = set()

        for entity in entities:
            # Get triples where this entity is head or tail
            for t in self._by_head.get(entity, []) + self._by_tail.get(entity, []):
                key = (t["head"], t["relation"], t["tail"])
                if key in seen_keys:
                    continue
                seen_keys.add(key)

                # Filter by organ if specified
                if organ and t["organ"] not in (organ, "general"):
                    continue

                candidates.append(t)

        # Sort by count
        candidates.sort(key=lambda x: -x["count"])
        return candidates[:top_k]

    # ------------------------------------------------------------------ #
    #  Formatting for prompt
    # ------------------------------------------------------------------ #

    @staticmethod
    def format_triples_for_prompt(triples: list[dict]) -> str:
        """Format triples as readable text for the VLM prompt."""
        lines = []
        for t in triples:
            rel = t["relation"]
            if rel == "HAS_FINDING":
                lines.append(f"- {t['head']} is commonly: {t['tail']} ({t['count']}x in training data)")
            elif rel == "MODIFIED_BY":
                lines.append(f"- {t['head']} is often modified by: {t['tail']} ({t['count']}x)")
            elif rel == "SUGGESTIVE_OF":
                lines.append(f"- {t['head']} may suggest: {t['tail']}")
            elif rel == "SITE_OF":
                lines.append(f"- {t['head']} affects: {t['tail']}")
            elif rel == "PART_OF":
                lines.append(f"- {t['head']} is part of: {t['tail']}")
            elif rel == "HAS_STATUS":
                lines.append(f"- {t['head']} status: {t['tail']}")
        return "\n".join(lines) if lines else "No relevant knowledge found."
