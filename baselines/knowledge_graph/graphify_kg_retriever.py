"""
GraphifyKGRetriever: Adapter that uses a graphify graph.json as the KG backend.

Drop-in replacement for KGRetriever — same interface, so KGInference works
unchanged. Just swap the retriever:

    # Before (triple-based KG):
    retriever = KGRetriever("kg_data/ent_kg.json")

    # After (graphify graph):
    retriever = GraphifyKGRetriever("path/to/graphify-out/graph.json")

    # Everything else stays the same:
    method = KGInference(model=model, retriever=retriever, kg_mode="pattern_b")
    result = method.inference(data_point)
"""

import json
from collections import defaultdict

from networkx.readwrite import json_graph
import networkx as nx

from utils.logger import setup_logger

logger = setup_logger(__name__)

# Organ keyword mapping (same as build_kg.py for consistency)
ORGAN_ANATOMY_MAP = {
    "ear": [
        "tympanic membrane", "external auditory canal", "cone of light",
        "malleus", "handle of the malleus", "incus", "stapes",
        "middle ear", "inner ear", "mastoid", "pars flaccida", "pars tensa",
        "umbo", "annulus", "epitympanum", "mesotympanum", "hypotympanum",
        "eustachian tube", "round window", "oval window", "cholesteatoma",
        "otitis media", "otosclerosis", "facial nerve", "cochlea",
        "vestibule", "semicircular canal", "myringoplasty", "tympanoplasty",
        "mastoidectomy", "stapedectomy", "paraganglioma", "glomus",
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


class GraphifyKGRetriever:
    """
    Loads a graphify graph.json and provides the same query interface
    as KGRetriever so it plugs directly into KGInference.
    """

    def __init__(self, graph_json_path: str):
        logger.info(f"Loading graphify graph from {graph_json_path} ...")
        with open(graph_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.G = json_graph.node_link_graph(data, edges="links")
        logger.info(
            f"Graphify graph loaded: {self.G.number_of_nodes()} nodes, "
            f"{self.G.number_of_edges()} edges"
        )

        # Convert graph edges to triple-like dicts for compatibility
        self.triples = []
        self._by_organ = defaultdict(list)
        self._by_head = defaultdict(list)
        self._by_tail = defaultdict(list)
        self._entity_names = set()

        for u, v, edge_data in self.G.edges(data=True):
            u_label = self.G.nodes[u].get("label", u).lower()
            v_label = self.G.nodes[v].get("label", v).lower()

            relation = edge_data.get("relation", "conceptually_related_to")
            confidence = edge_data.get("confidence", "INFERRED")
            confidence_score = edge_data.get("confidence_score", 0.5)

            # Map graphify relations to KG-style relations
            kg_relation = self._map_relation(relation)
            organ = self._detect_organ(u_label, v_label)

            triple = {
                "head": u_label,
                "head_type": self._infer_type(u_label),
                "relation": kg_relation,
                "tail": v_label,
                "tail_type": self._infer_type(v_label),
                "organ": organ,
                "count": max(1, int(confidence_score * 10)),
                "sources": [edge_data.get("source_file", "graphify")],
                "confidence": confidence,
                "confidence_score": confidence_score,
            }
            self.triples.append(triple)
            self._by_organ[organ].append(triple)
            self._by_head[u_label].append(triple)
            self._by_tail[v_label].append(triple)
            self._entity_names.add(u_label)
            self._entity_names.add(v_label)

        # Sort entity names by length (longest first) for greedy matching
        self._sorted_entities = sorted(self._entity_names, key=len, reverse=True)

        self.metadata = {
            "total_triples": len(self.triples),
            "unique_entities": len(self._entity_names),
        }
        logger.info(
            f"Indexed: {len(self.triples)} triples, "
            f"{len(self._entity_names)} entities"
        )

    # ------------------------------------------------------------------ #
    #  Mapping helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _map_relation(graphify_relation: str) -> str:
        """Map graphify edge relations to KG triple relations."""
        mapping = {
            "references": "HAS_FINDING",
            "conceptually_related_to": "HAS_FINDING",
            "shows": "HAS_FINDING",
            "depicts": "HAS_FINDING",
            "calls": "PART_OF",
            "implements": "PART_OF",
            "shares_data_with": "SITE_OF",
            "semantically_similar_to": "SUGGESTIVE_OF",
            "rationale_for": "SUGGESTIVE_OF",
            "cites": "HAS_FINDING",
        }
        return mapping.get(graphify_relation, "HAS_FINDING")

    @staticmethod
    def _detect_organ(head: str, tail: str) -> str:
        """Detect which organ a triple belongs to based on entity names."""
        combined = f"{head} {tail}"
        for organ, keywords in ORGAN_ANATOMY_MAP.items():
            for kw in keywords:
                if kw in combined:
                    return organ
        return "general"

    @staticmethod
    def _infer_type(label: str) -> str:
        """Infer entity type from label text."""
        finding_keywords = [
            "erythema", "edema", "perforation", "retraction", "effusion",
            "inflammation", "granulation", "stenosis", "erosion", "mass",
            "lesion", "discharge", "swelling", "congestion", "opacity",
            "calcification", "hemorrhage", "polyp", "debris",
        ]
        disease_keywords = [
            "cholesteatoma", "otitis", "myringitis", "otomycosis",
            "schwannoma", "carcinoma", "paraganglioma", "otosclerosis",
            "tympanosclerosis", "meningioma", "dysplasia",
        ]
        anatomy_keywords = [
            "membrane", "canal", "nerve", "artery", "bone", "cochlea",
            "vestibule", "malleus", "incus", "stapes", "sinus", "window",
            "cavity", "cartilage", "ligament", "tendon", "muscle",
        ]
        procedure_keywords = [
            "tympanoplasty", "mastoidectomy", "myringoplasty", "stapedectomy",
            "canalplasty", "implant", "surgery", "approach",
        ]

        label_lower = label.lower()
        for kw in disease_keywords:
            if kw in label_lower:
                return "Disease"
        for kw in finding_keywords:
            if kw in label_lower:
                return "Finding"
        for kw in procedure_keywords:
            if kw in label_lower:
                return "Region"
        for kw in anatomy_keywords:
            if kw in label_lower:
                return "Anatomy"
        return "Finding"

    # ------------------------------------------------------------------ #
    #  Pattern A: Label lookup (same interface as KGRetriever)
    # ------------------------------------------------------------------ #

    def retrieve_by_organ(self, organ: str, top_k: int = 15) -> list[dict]:
        """Retrieve top-k triples for an organ, ranked by confidence."""
        organ_triples = self._by_organ.get(organ, [])
        general_triples = self._by_organ.get("general", [])

        candidates = organ_triples + general_triples
        # Sort by confidence_score (highest first)
        candidates.sort(key=lambda x: -x.get("confidence_score", 0.5))
        return candidates[:top_k]

    # ------------------------------------------------------------------ #
    #  Pattern B: Entity-based retrieval from draft
    # ------------------------------------------------------------------ #

    def extract_entities_from_text(self, text: str) -> list[str]:
        """Extract known graph entities from text using greedy string matching."""
        text_lower = text.lower()
        found = []
        used_spans = []

        for entity in self._sorted_entities:
            if len(entity) < 3:
                continue

            start = text_lower.find(entity)
            if start == -1:
                continue

            end = start + len(entity)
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
        """Retrieve triples related to specific entities."""
        candidates = []
        seen_keys = set()

        for entity in entities:
            for t in self._by_head.get(entity, []) + self._by_tail.get(entity, []):
                key = (t["head"], t["relation"], t["tail"])
                if key in seen_keys:
                    continue
                seen_keys.add(key)

                if organ and t["organ"] not in (organ, "general"):
                    continue

                candidates.append(t)

        candidates.sort(key=lambda x: -x.get("confidence_score", 0.5))
        return candidates[:top_k]

    # ------------------------------------------------------------------ #
    #  BFS context: richer retrieval using graph structure
    # ------------------------------------------------------------------ #

    def retrieve_bfs_context(
        self, entities: list[str], organ: str = None, depth: int = 2, top_k: int = 20
    ) -> list[dict]:
        """
        Graph-aware retrieval: BFS from matched nodes up to `depth` hops.
        Returns more context than entity-only lookup by traversing neighbors.
        """
        # Find matching node IDs
        start_nodes = set()
        for entity in entities:
            entity_lower = entity.lower()
            for nid, ndata in self.G.nodes(data=True):
                label = ndata.get("label", "").lower()
                if entity_lower in label or label in entity_lower:
                    start_nodes.add(nid)

        if not start_nodes:
            return []

        # BFS traversal
        visited = set(start_nodes)
        frontier = set(start_nodes)
        for _ in range(depth):
            next_frontier = set()
            for n in frontier:
                for neighbor in self.G.neighbors(n):
                    if neighbor not in visited:
                        next_frontier.add(neighbor)
                        visited.add(neighbor)
            frontier = next_frontier

        # Collect all edges in the subgraph
        candidates = []
        seen_keys = set()
        for u, v, edge_data in self.G.edges(data=True):
            if u not in visited and v not in visited:
                continue
            u_label = self.G.nodes[u].get("label", u).lower()
            v_label = self.G.nodes[v].get("label", v).lower()

            key = (u_label, edge_data.get("relation", ""), v_label)
            if key in seen_keys:
                continue
            seen_keys.add(key)

            edge_organ = self._detect_organ(u_label, v_label)
            if organ and edge_organ not in (organ, "general"):
                continue

            triple = {
                "head": u_label,
                "head_type": self._infer_type(u_label),
                "relation": self._map_relation(edge_data.get("relation", "")),
                "tail": v_label,
                "tail_type": self._infer_type(v_label),
                "organ": edge_organ,
                "count": max(1, int(edge_data.get("confidence_score", 0.5) * 10)),
                "sources": [edge_data.get("source_file", "graphify")],
                "confidence": edge_data.get("confidence", "INFERRED"),
                "confidence_score": edge_data.get("confidence_score", 0.5),
            }
            candidates.append(triple)

        candidates.sort(key=lambda x: -x.get("confidence_score", 0.5))
        return candidates[:top_k]

    # ------------------------------------------------------------------ #
    #  Formatting (same static method as KGRetriever)
    # ------------------------------------------------------------------ #

    @staticmethod
    def format_triples_for_prompt(triples: list[dict]) -> str:
        """Format triples as readable text for the VLM prompt."""
        lines = []
        for t in triples:
            rel = t["relation"]
            conf = t.get("confidence", "INFERRED")
            score = t.get("confidence_score", 0.5)
            tag = f"[{conf} {score:.1f}]" if conf != "EXTRACTED" else ""

            if rel == "HAS_FINDING":
                lines.append(f"- {t['head']} is associated with: {t['tail']} {tag}")
            elif rel == "MODIFIED_BY":
                lines.append(f"- {t['head']} is often modified by: {t['tail']} {tag}")
            elif rel == "SUGGESTIVE_OF":
                lines.append(f"- {t['head']} may suggest: {t['tail']} {tag}")
            elif rel == "SITE_OF":
                lines.append(f"- {t['head']} affects: {t['tail']} {tag}")
            elif rel == "PART_OF":
                lines.append(f"- {t['head']} is part of: {t['tail']} {tag}")
            elif rel == "HAS_STATUS":
                lines.append(f"- {t['head']} status: {t['tail']} {tag}")
            else:
                lines.append(f"- {t['head']} → {t['tail']} ({rel}) {tag}")
        return "\n".join(lines) if lines else "No relevant knowledge found."
