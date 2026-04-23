class PromptTemplates:
    """Centralized prompt templates for all baselines."""

    # ------------------------------------------------------------------ #
    #  Baseline 1 - Direct Inference
    # ------------------------------------------------------------------ #
    DIRECT_INFERENCE = (
        "This is an endoscopic image of the {organ} region "
        "(classification: {classification}). "
        "Describe the clinical findings concisely in plain text. "
        "List each finding on a separate line. "
        "Do NOT use bullet points, headers, bold text, or markdown formatting. "
        "Do NOT explain or elaborate. Only state the observable findings. "
        "If the image appears normal, simply write \"normal\".\n\n"
        "Example abnormal output:\n"
        "edema and erythema of the arytenoid cartilages\n"
        "the vocal cords are erythematous\n\n"
        "Example normal output:\n"
        "normal"
    )

    DIRECT_INFERENCE_SIMPLE = (
        "This is an ENT endoscopic image of the {organ} region. "
        "Describe the clinical findings concisely in plain text. "
        "List each finding on a separate line. "
        "Do NOT use bullet points, headers, bold text, or markdown formatting. "
        "If the image appears normal, simply write \"normal\"."
    )

    # ------------------------------------------------------------------ #
    #  Baseline 2 - Finetune LoRA
    #  Uses the same prompt as Direct Inference so that any performance
    #  difference is purely from fine-tuning, not prompt variation.
    # ------------------------------------------------------------------ #
    FINETUNE_LORA = DIRECT_INFERENCE

    # ------------------------------------------------------------------ #
    #  Baseline 3 - RAG Retrieval
    #  Same base instruction as Direct Inference, but with retrieved
    #  descriptions from similar training images as additional context.
    # ------------------------------------------------------------------ #
    RAG_RETRIEVAL = (
        "This is an endoscopic image of the {organ} region "
        "(classification: {classification}). "
        "Below are descriptions from similar endoscopic images for reference:\n\n"
        "{retrieved_descriptions}\n\n"
        "Based on the image and the references above, "
        "describe the clinical findings concisely in plain text. "
        "List each finding on a separate line. "
        "Do NOT use bullet points, headers, bold text, or markdown formatting. "
        "Do NOT explain or elaborate. Only state the observable findings. "
        "If the image appears normal, simply write \"normal\"."
    )

    # ------------------------------------------------------------------ #
    #  Combined: RAG + KG
    # ------------------------------------------------------------------ #
    RAG_KG_COMBINED = (
        "This is an endoscopic image of the {organ} region "
        "(classification: {classification}). "
        "Below is relevant clinical knowledge from a medical knowledge graph:\n\n"
        "{kg_context}\n\n"
        "Below are descriptions from similar endoscopic images for reference:\n\n"
        "{retrieved_descriptions}\n\n"
        "Based on the image, the clinical knowledge, and the references above, "
        "describe the clinical findings concisely in plain text. "
        "List each finding on a separate line. "
        "Do NOT use bullet points, headers, bold text, or markdown formatting. "
        "Do NOT explain or elaborate. Only state the observable findings. "
        "If the image appears normal, simply write \"normal\"."
    )

    # ------------------------------------------------------------------ #
    #  Combined: RAG + KG Pattern B (draft-then-refine with RAG)
    # ------------------------------------------------------------------ #
    RAG_KG_REFINE = (
        "This is an endoscopic image of the {organ} region "
        "(classification: {classification}). "
        "Your initial description of this image was:\n"
        "\"{draft}\"\n\n"
        "Related clinical knowledge from the knowledge graph:\n"
        "{kg_context}\n\n"
        "Descriptions from similar endoscopic images:\n"
        "{retrieved_descriptions}\n\n"
        "Review your initial description against the knowledge and references above. "
        "Add any findings you may have missed that are visible in the image. "
        "Remove any findings that are not observable. "
        "Output the final description concisely in plain text. "
        "List each finding on a separate line. "
        "Do NOT use bullet points, headers, bold text, or markdown formatting. "
        "If the image appears normal, simply write \"normal\"."
    )

    # ------------------------------------------------------------------ #
    #  Baseline 4 - Knowledge Graph (Pattern A: label lookup)
    # ------------------------------------------------------------------ #
    KNOWLEDGE_GRAPH = (
        "This is an endoscopic image of the {organ} region "
        "(classification: {classification}). "
        "Below is relevant clinical knowledge from a medical knowledge graph:\n\n"
        "{kg_context}\n\n"
        "Based on the image and the clinical knowledge above, "
        "describe the clinical findings concisely in plain text. "
        "List each finding on a separate line. "
        "Do NOT use bullet points, headers, bold text, or markdown formatting. "
        "Do NOT explain or elaborate. Only state the observable findings. "
        "If the image appears normal, simply write \"normal\"."
    )

    # ------------------------------------------------------------------ #
    #  Baseline 4C - Knowledge Graph (Pattern C: image-grounded)
    # ------------------------------------------------------------------ #
    KG_IMAGE_GROUNDED = (
        "This is an endoscopic image of the {organ} region "
        "(classification: {classification}).\n\n"
        "The following anatomical structures are most visually similar to this image, "
        "along with their associated clinical knowledge from a medical knowledge graph:\n\n"
        "{subgraph_block}\n\n"
        "Using the image and the anatomy-specific clinical knowledge above, "
        "describe the clinical findings concisely in plain text. "
        "List each finding on a separate line. "
        "Do NOT list findings for anatomies you do not actually observe in the image. "
        "Do NOT use bullet points, headers, bold text, or markdown formatting. "
        "If the image appears normal, simply write \"normal\"."
    )

    # ------------------------------------------------------------------ #
    #  Baseline 4 - Knowledge Graph (Pattern B: draft-then-refine)
    # ------------------------------------------------------------------ #
    KNOWLEDGE_GRAPH_REFINE = (
        "This is an endoscopic image of the {organ} region "
        "(classification: {classification}). "
        "Your initial description of this image was:\n"
        "\"{draft}\"\n\n"
        "Related clinical knowledge from the knowledge graph:\n"
        "{kg_context}\n\n"
        "Review your initial description against the knowledge above. "
        "Add any findings you may have missed that are visible in the image. "
        "Remove any findings that are not observable. "
        "Output the final description concisely in plain text. "
        "List each finding on a separate line. "
        "Do NOT use bullet points, headers, bold text, or markdown formatting. "
        "If the image appears normal, simply write \"normal\"."
    )

    # ------------------------------------------------------------------ #
    #  CT Head & Neck - Direct Inference (Conclusion)
    #  Prompt style matches Med3DVLM training (simple question, no system prompt)
    # ------------------------------------------------------------------ #
    CT_DIRECT_CONCLUSION = (
        "What conclusions can you draw from the observations in this image?"
    )

    CT_RAG_CONCLUSION = (
        "Below are conclusions from similar CT scans for reference:\n\n"
        "{retrieved_conclusions}\n\n"
        "Based on the image and the references above, "
        "what conclusions can you draw from the observations in this image?"
    )

    CT_SYSTEM_PROMPT = None

    @classmethod
    def format_ct_direct_conclusion(cls) -> str:
        return cls.CT_DIRECT_CONCLUSION

    @classmethod
    def format_rag_kg_refine(cls, organ: str, classification: str, draft: str, kg_context: str, retrieved_descriptions: str) -> str:
        return cls.RAG_KG_REFINE.format(
            organ=organ,
            classification=classification,
            draft=draft,
            kg_context=kg_context,
            retrieved_descriptions=retrieved_descriptions,
        )

    @classmethod
    def format_rag_kg_combined(cls, organ: str, classification: str, kg_context: str, retrieved_descriptions: str) -> str:
        return cls.RAG_KG_COMBINED.format(
            organ=organ,
            classification=classification,
            kg_context=kg_context,
            retrieved_descriptions=retrieved_descriptions,
        )

    @classmethod
    def format_direct_inference(cls, organ: str, classification: str) -> str:
        return cls.DIRECT_INFERENCE.format(
            organ=organ,
            classification=classification,
        )

    @classmethod
    def format_direct_inference_simple(cls, organ: str) -> str:
        return cls.DIRECT_INFERENCE_SIMPLE.format(organ=organ)

    @classmethod
    def format_finetune_lora(cls, organ: str, classification: str) -> str:
        return cls.FINETUNE_LORA.format(
            organ=organ,
            classification=classification,
        )

    @classmethod
    def format_rag_retrieval(cls, organ: str, classification: str, retrieved_descriptions: str) -> str:
        return cls.RAG_RETRIEVAL.format(
            organ=organ,
            classification=classification,
            retrieved_descriptions=retrieved_descriptions,
        )

    @classmethod
    def format_kg_image_grounded(cls, organ: str, classification: str, subgraph_block: str) -> str:
        return cls.KG_IMAGE_GROUNDED.format(
            organ=organ,
            classification=classification,
            subgraph_block=subgraph_block,
        )

    @classmethod
    def format_knowledge_graph(cls, organ: str, classification: str, kg_context: str) -> str:
        return cls.KNOWLEDGE_GRAPH.format(
            organ=organ,
            classification=classification,
            kg_context=kg_context,
        )

    @classmethod
    def format_knowledge_graph_refine(cls, organ: str, classification: str, draft: str, kg_context: str) -> str:
        return cls.KNOWLEDGE_GRAPH_REFINE.format(
            organ=organ,
            classification=classification,
            draft=draft,
            kg_context=kg_context,
        )
