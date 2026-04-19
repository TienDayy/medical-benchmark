"""
Preprocess the AbsHeNe dataset into the CT_dataset format expected by the
medical-benchmark data loader.

Input layout:
    abshene_dataset/
        abshene_train.csv   # CASE_ID, ..., DESCRIPTION, CONCLUSION
        abshene_test.csv    # same columns
        test/
            images/<case_id>/<case_id>_slice<N>.png  # PNG slices
            masks/<case_id>/...

Output layout (matches existing CT_dataset / MasHene_65):
    <output_dir>/
        test/images/<case_id>.nrrd        # stacked 3D volume
        (train/val dirs are created empty — train PNGs are not provided)
    <mapping_dir>/
        test_mapping.json                 # {case_id: CONCLUSION}
        train_mapping.json                # {case_id: CONCLUSION} (text-only,
                                            no physical images)

Usage:
    python scripts/preprocess_abshene.py \
        --abshene_dir /path/to/abshene_dataset \
        --output_dir /path/to/abshene_ct_dataset \
        --mapping_dir /path/to/splitted_data_id/abshene
"""

import argparse
import csv
import json
import os
import re

import numpy as np
import SimpleITK as sitk
from PIL import Image
from tqdm import tqdm


SLICE_RE = re.compile(r"slice(\d+)", re.IGNORECASE)


def _clean_text(s: str) -> str:
    """Fix common CSV corruption artifacts in abshene text."""
    # The CSV contains literal U+FFFD replacement chars (ef bf bd) in place
    # of multiplication signs (×). Standalone '?' between digits has the
    # same origin. Replace both with 'x'.
    s = s.replace("\ufffd", "x")
    # '?' surrounded by digit context (e.g. '37?29' or '20?10?mm')
    s = re.sub(r"(\d)\s*\?\s*(\d)", r"\1x\2", s)
    s = re.sub(r"(\d)\s*\?\s*(mm|cm|MM|CM)", r"\1 \2", s)
    return s


def read_csv(path: str) -> dict:
    """Read abshene CSV and return {case_id: cleaned conclusion}."""
    mapping = {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        rows = list(reader)

    # Find header row (starts with CASE_ID)
    header_idx = None
    for i, row in enumerate(rows):
        if row and row[0].strip() == "CASE_ID":
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(f"No CASE_ID header found in {path}")

    header = [c.strip() for c in rows[header_idx]]
    case_col = header.index("CASE_ID")
    concl_col = header.index("CONCLUSION")

    for row in rows[header_idx + 1:]:
        if len(row) <= max(case_col, concl_col):
            continue
        case_id = row[case_col].strip()
        conclusion = _clean_text(row[concl_col].strip())
        if case_id and conclusion:
            mapping[case_id] = conclusion

    return mapping


def stack_case_to_nrrd(case_dir: str, output_path: str) -> bool:
    """Stack PNG slices for one case into a 3D NRRD volume."""
    png_files = [f for f in os.listdir(case_dir) if f.lower().endswith(".png")]
    if not png_files:
        return False

    def slice_num(fname):
        m = SLICE_RE.search(fname)
        return int(m.group(1)) if m else -1

    png_files.sort(key=slice_num)

    slices = []
    for fname in png_files:
        img = Image.open(os.path.join(case_dir, fname)).convert("L")
        slices.append(np.array(img, dtype=np.uint8))

    # Check consistent shape (skip outliers)
    from collections import Counter
    shapes = [s.shape for s in slices]
    common_shape = Counter(shapes).most_common(1)[0][0]
    slices = [s for s in slices if s.shape == common_shape]

    volume = np.stack(slices, axis=0)  # (D, H, W)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    sitk.WriteImage(sitk.GetImageFromArray(volume), output_path, True)
    return True


def preprocess_split(
    abshene_dir: str,
    output_dir: str,
    split: str,  # "test" or "train"
    mapping: dict,
) -> dict:
    """Convert all PNG case folders in a split to NRRD volumes.

    Returns the subset of the mapping for which images were actually produced.
    """
    images_src = os.path.join(abshene_dir, split, "images")
    if not os.path.isdir(images_src):
        print(f"[SKIP] {images_src} does not exist — no images for {split}")
        return {}

    out_images = os.path.join(output_dir, split, "images")
    os.makedirs(out_images, exist_ok=True)

    produced = {}
    case_dirs = [d for d in os.listdir(images_src)
                 if os.path.isdir(os.path.join(images_src, d))]

    for case_id in tqdm(case_dirs, desc=f"Stacking {split}"):
        case_dir = os.path.join(images_src, case_id)
        out_path = os.path.join(out_images, f"{case_id}.nrrd")
        if stack_case_to_nrrd(case_dir, out_path):
            if case_id in mapping:
                produced[case_id] = mapping[case_id]
            else:
                print(f"[WARN] {case_id} has images but no CSV entry")

    return produced


def main():
    parser = argparse.ArgumentParser(description="Preprocess AbsHeNe to CT_dataset format")
    parser.add_argument("--abshene_dir", type=str, required=True,
                        help="Path to abshene_dataset root")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Where to write train/val/test NRRD volumes")
    parser.add_argument("--mapping_dir", type=str, required=True,
                        help="Where to write test_mapping.json and train_mapping.json")
    args = parser.parse_args()

    os.makedirs(args.mapping_dir, exist_ok=True)

    # Load CSVs
    train_csv = os.path.join(args.abshene_dir, "abshene_train.csv")
    test_csv = os.path.join(args.abshene_dir, "abshene_test.csv")
    train_map = read_csv(train_csv) if os.path.exists(train_csv) else {}
    test_map = read_csv(test_csv) if os.path.exists(test_csv) else {}
    print(f"Loaded {len(train_map)} train rows, {len(test_map)} test rows from CSVs")

    # Preprocess test split (images present)
    test_produced = preprocess_split(
        args.abshene_dir, args.output_dir, "test", test_map,
    )
    with open(os.path.join(args.mapping_dir, "test_mapping.json"), "w",
              encoding="utf-8") as f:
        json.dump(test_produced, f, ensure_ascii=False, indent=2)
    print(f"Wrote test_mapping.json with {len(test_produced)} entries")

    # Preprocess train split if physical images exist
    train_produced = preprocess_split(
        args.abshene_dir, args.output_dir, "train", train_map,
    )
    if train_produced:
        with open(os.path.join(args.mapping_dir, "train_mapping.json"), "w",
                  encoding="utf-8") as f:
            json.dump(train_produced, f, ensure_ascii=False, indent=2)
        print(f"Wrote train_mapping.json with {len(train_produced)} entries")
    else:
        # Save full text-only train mapping for potential RAG/text use
        text_only_path = os.path.join(args.mapping_dir, "train_mapping_text_only.json")
        with open(text_only_path, "w", encoding="utf-8") as f:
            json.dump(train_map, f, ensure_ascii=False, indent=2)
        print(f"No train images found. Wrote text-only mapping ({len(train_map)} "
              f"entries) to {text_only_path}")


if __name__ == "__main__":
    main()
