"""
indexer.py
----------
Offline indexing pipeline:
  1. Scan files using OS APIs (scanner.py)
  2. Extract ONLY emphasised text per file (extractor.py)
  3. Fit TF-IDF vocabulary from all extracted texts (vectoriser.py)
  4. Transform each document to a TF-IDF vector
  5. Save vectors + metadata to disk

WHY ONLY EMPHASISED TEXT?
--------------------------
By passing only bold/italic/underlined/heading text to the vectoriser,
we ensure that:
  - The vocabulary is built from IMPORTANT words only
  - Each file's vector represents its key topics, not filler sentences
  - Search results match the most significant parts of each file
  - The vector store is smaller and faster to search

Run this once (or after adding new files):
    python indexer.py
"""

import json
import logging
import os
import time

from tqdm import tqdm

from config import (
    ROOT_DIR, INDEX_DIR, META_FILE, VECTORS_NPY,
    MAX_CONTENT_CHARS
)
from scanner    import scan_files
from extractor  import extract_text
from vectoriser import TFIDFVectoriser

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _build_document_text(meta: dict) -> str:
    """
    Combine filename + EMPHASISED file content into one string.

    The filename is repeated 3 times at the start.
    This boosts name-based search: a query like "quarterly report"
    will rank 'quarterly_report.xlsx' higher because the name
    contributes more weight to the TF-IDF vector.

    After the filename, we append only the emphasised text extracted
    from the file (bold, italic, headings, highlighted — NOT body text).
    """
    name_stem = (
        os.path.splitext(meta["name"])[0]
        .replace("_", " ")
        .replace("-", " ")
    )
    # Extract ONLY emphasised text (bold/italic/underline/heading/large font)
    emphasised = extract_text(meta["path"], max_chars=MAX_CONTENT_CHARS)

    return f"{name_stem} {name_stem} {name_stem} {emphasised}".strip()


def _save_vectors(vectors: list, path: str) -> None:
    """
    Save vectors to a plain-text file — no NumPy or binary formats.

    File format:
      Line 1: "N D"        → number of vectors and dimensions
      Line 2…N+1: floats   → space-separated values for each vector

    This is fully human-readable and loads with pure Python.
    """
    n = len(vectors)
    d = len(vectors[0]) if vectors else 0
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{n} {d}\n")
        for vec in vectors:
            f.write(" ".join(f"{x:.6f}" for x in vec) + "\n")
    logger.info(f"Vectors saved → {path}  ({n} vectors, dim={d})")


def build_index(root_dir: str = ROOT_DIR) -> None:
    """
    Full indexing pipeline. Overwrites any existing index.

    Steps:
      1. Scan directory for supported files
      2. Extract emphasised text from each file
      3. Fit TF-IDF vectoriser on extracted texts
      4. Transform documents to TF-IDF vectors
      5. Save vectors, vocabulary, and metadata
    """
    os.makedirs(INDEX_DIR, exist_ok=True)
    t0 = time.time()

    # Step 1: Scan files 
    logger.info(f"Scanning: {root_dir}")
    file_metas = scan_files(root_dir)
    if not file_metas:
        logger.error("No files found. Check ROOT_DIR in config.py.")
        return

    # Step 2: Extract emphasised text 
    logger.info("Extracting emphasised text (bold/italic/headings)...")
    documents   = []
    valid_metas = []

    for meta in tqdm(file_metas, desc="Extracting"):
        doc_text = _build_document_text(meta)
        documents.append(doc_text)
        valid_metas.append(meta)

    #  Step 3: Fit TF-IDF vectoriser
    # This learns which words are important across ALL files
    vectoriser = TFIDFVectoriser()
    vectoriser.fit(documents)
    vectoriser.save()

    # ── Step 4: Transform each document to a TF-IDF vector 
    logger.info("Generating TF-IDF vectors...")
    vectors = []
    for doc_text in tqdm(documents, desc="Vectorising"):
        vec = vectoriser.transform(doc_text)
        vectors.append(vec)

    # ── Step 5: Save everything 
    _save_vectors(vectors, VECTORS_NPY)

    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(valid_metas, f, indent=2, ensure_ascii=False)
    logger.info(f"Metadata saved → {META_FILE}")

    elapsed = round(time.time() - t0, 1)
    logger.info(
        f"\nIndexing complete in {elapsed}s\n"
        f"  Files indexed : {len(valid_metas)}\n"
        f"  Vocabulary    : {vectoriser.vocab_size} terms\n"
        f"  Vector dim    : {vectoriser.vocab_size}\n"
        f"  Index dir     : {INDEX_DIR}"
    )


if __name__ == "__main__":
    build_index()
