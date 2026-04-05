"""
Step 1: PDF Ingestion - Convert ENT textbook PDFs to clean Markdown.

Uses Docling for high-accuracy PDF-to-markdown conversion.

Usage:
    cd medical-benchmark
    python -m baselines.knowledge_graph.pdf_ingestion \
        --textbook_dir ../final_books \
        --output_dir ./kg_data/textbook_md
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from utils.logger import setup_logger

logger = setup_logger(__name__)


def convert_pdf_to_markdown(pdf_path: str, output_dir: str):
    """Convert a single PDF to markdown using Docling."""
    from docling.document_converter import DocumentConverter

    pdf_name = Path(pdf_path).stem
    output_path = os.path.join(output_dir, f"{pdf_name}.md")

    logger.info(f"Converting: {pdf_path}")
    logger.info(f"Output: {output_path}")

    converter = DocumentConverter()
    result = converter.convert(pdf_path)
    markdown_text = result.document.export_to_markdown()

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(markdown_text)

    logger.info(f"Done. Output size: {len(markdown_text)} characters, {len(markdown_text.splitlines())} lines")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Convert ENT textbook PDFs to Markdown")
    parser.add_argument("--textbook_dir", type=str, required=True,
                        help="Directory containing textbook PDFs")
    parser.add_argument("--output_dir", type=str, default="./kg_data/textbook_md",
                        help="Directory to save markdown outputs")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Find all PDFs
    pdf_files = sorted([
        os.path.join(args.textbook_dir, f)
        for f in os.listdir(args.textbook_dir)
        if f.lower().endswith(".pdf")
    ])

    if not pdf_files:
        logger.error(f"No PDF files found in {args.textbook_dir}")
        return

    logger.info(f"Found {len(pdf_files)} PDF files:")
    for pdf in pdf_files:
        logger.info(f"  - {os.path.basename(pdf)}")

    # Convert each PDF
    for pdf_path in pdf_files:
        try:
            convert_pdf_to_markdown(pdf_path, args.output_dir)
        except Exception as e:
            logger.error(f"Failed to convert {pdf_path}: {e}")
            raise

    logger.info(f"All done. Markdown files saved to {args.output_dir}")


if __name__ == "__main__":
    main()
