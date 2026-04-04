class PromptTemplates:
    """Centralized prompt templates for all baselines."""

    # ------------------------------------------------------------------ #
    #  Baseline 1 - Direct Inference
    # ------------------------------------------------------------------ #
    DIRECT_INFERENCE = (
        "This is an endoscopic image of the {organ} region "
        "(classification: {classification}, type: {abnormality_type}). "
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
    #  Baseline 2 - Finetune LoRA (same prompt, model is fine-tuned)
    # ------------------------------------------------------------------ #
    FINETUNE_LORA = (
        "Describe this ENT medical image in detail. "
        "The image is from the {organ} region. "
        "Provide a clinical description of the findings."
    )

    # ------------------------------------------------------------------ #
    #  Baseline 3 - RAG Retrieval
    # ------------------------------------------------------------------ #
    RAG_RETRIEVAL = (
        "You are an expert ENT physician. "
        "Given the following endoscopic image of the {organ} region, "
        "and the reference descriptions from similar images below, "
        "provide a detailed clinical description of the findings.\n\n"
        "Reference descriptions from similar cases:\n"
        "{retrieved_descriptions}\n\n"
        "Now describe the given image:"
    )

    # ------------------------------------------------------------------ #
    #  Baseline 4 - Knowledge Graph
    # ------------------------------------------------------------------ #
    KNOWLEDGE_GRAPH = (
        "You are an expert ENT physician. "
        "Given the following endoscopic image of the {organ} region, "
        "and the relevant medical knowledge extracted from a knowledge graph:\n\n"
        "{kg_context}\n\n"
        "Provide a detailed clinical description of the findings in the image."
    )

    @classmethod
    def format_direct_inference(cls, organ: str, classification: str, abnormality_type: str) -> str:
        return cls.DIRECT_INFERENCE.format(
            organ=organ,
            classification=classification,
            abnormality_type=abnormality_type,
        )

    @classmethod
    def format_direct_inference_simple(cls, organ: str) -> str:
        return cls.DIRECT_INFERENCE_SIMPLE.format(organ=organ)

    @classmethod
    def format_finetune_lora(cls, organ: str) -> str:
        return cls.FINETUNE_LORA.format(organ=organ)

    @classmethod
    def format_rag_retrieval(cls, organ: str, retrieved_descriptions: str) -> str:
        return cls.RAG_RETRIEVAL.format(
            organ=organ,
            retrieved_descriptions=retrieved_descriptions,
        )

    @classmethod
    def format_knowledge_graph(cls, organ: str, kg_context: str) -> str:
        return cls.KNOWLEDGE_GRAPH.format(
            organ=organ,
            kg_context=kg_context,
        )
