"""
searcher.py
-----------
Custom vector search engine — no FAISS, no NumPy for the math.
Every algorithm implemented from scratch in pure Python.

TWO ALGORITHMS:
===============

ALGORITHM 1 — TF-IDF Query Vectorisation:
    The user's query is converted to a TF-IDF vector using the SAME
    vocabulary learned during indexing. This puts the query and all
    documents in the same vector space so they can be compared.

ALGORITHM 2 — Cosine Similarity via Dot Product:
    Because all vectors are L2-normalised (length = 1), cosine similarity
    reduces to a simple dot product:

        cosine_similarity(A, B) = A · B = Σ Aᵢ × Bᵢ

    A score of 1.0 = identical direction (same topic)
    A score of 0.0 = orthogonal (completely unrelated)
    A score < 0    = opposite (shouldn't happen for TF-IDF)

ALGORITHM 3 — Heap-based Top-K Selection:
    Instead of computing all scores and sorting them (O(N log N)),
    we use a min-heap of size K to track the top-K results:

        For each document:
          - If heap has < K items → push (score, doc_idx)
          - Else if score > heap[0] (worst in top-K) → replace

    This runs in O(N log K) time — much faster when K << N.
    e.g. K=15, N=5000: heap approach is ~333× fewer comparisons.

WHY THESE ALGORITHMS SUIT THE PROJECT:
---------------------------------------
Since we only indexed EMPHASISED text (bold/italic/headings),
the TF-IDF vectors are focused on important keywords.
Cosine similarity then measures how much the query's important
keywords overlap with each file's important keywords.
The result: precise matches on the content that actually matters.
"""

import heapq
import json
import logging
import math
import os

from config import (
    META_FILE,
    MIN_SCORE,
    TOP_K,
    VECTORS_NPY,
    VOCAB_FILE,
)
from vectoriser import TFIDFVectoriser

logger = logging.getLogger(__name__)

# ── Module-level cache — loaded once per session
_doc_vectors = None   # list[list[float]] — all document TF-IDF vectors
_metadata    = None   # list[dict]        — file metadata
_vectoriser  = None   # TFIDFVectoriser   — for converting query to vector


def _load_resources() -> None:
    """
    Lazily load vectoriser, vectors, and metadata into memory.
    All three are cached — subsequent calls return instantly.
    """
    global _doc_vectors, _metadata, _vectoriser

    if _vectoriser is None:
        if not os.path.exists(VOCAB_FILE):
            raise FileNotFoundError(
                "vocabulary.json not found. Run indexer.py first."
            )
        _vectoriser = TFIDFVectoriser.load()

    if _doc_vectors is None:
        if not os.path.exists(VECTORS_NPY):
            raise FileNotFoundError(
                "vectors.txt not found. Run indexer.py first."
            )
        _doc_vectors = _load_vectors_from_file(VECTORS_NPY)
        logger.info(
            f"Loaded {len(_doc_vectors)} document vectors  "
            f"(dim={len(_doc_vectors[0]) if _doc_vectors else 0})"
        )

    if _metadata is None:
        with open(META_FILE, "r", encoding="utf-8") as f:
            _metadata = json.load(f)


def _load_vectors_from_file(path: str) -> list:
    """
    Load vectors from plain-text file saved by indexer.py.

    Format:
      Line 0: "N D"    (number of vectors, number of dimensions)
      Lines 1…N: space-separated floats

    Returns list of lists (pure Python — no NumPy).
    """
    vectors = []
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split()
        n, d   = int(header[0]), int(header[1])
        for _ in range(n):
            line = f.readline().strip()
            vec  = [float(x) for x in line.split()]
            vectors.append(vec)
    logger.info(f"Read {len(vectors)} vectors of dim {d} from {path}")
    return vectors


# ── Core algorithm implementations 

def _dot_product(a: list, b: list) -> float:
    """
    Dot product of two equal-length vectors.

    Formula: A · B = Σ Aᵢ × Bᵢ   for i = 0 … D-1

    Since both vectors are L2-normalised (||A|| = ||B|| = 1),
    this equals cosine similarity:
        cos(A, B) = (A · B) / (||A|| × ||B||) = A · B

    Time complexity: O(D) where D = vocabulary size
    Space complexity: O(1) — computed in a single pass

    Args:
        a, b: two lists of floats of the same length
    Returns:
        scalar dot product value
    """
    total = 0.0
    length = min(len(a), len(b))
    for i in range(length):
        total += a[i] * b[i]
    return total


def _cosine_similarity_full(a: list, b: list) -> float:
    """
    Full cosine similarity — safe for non-normalised vectors.
    Used as a verification/fallback method.

    Formula: cos(A, B) = (A · B) / (||A|| × ||B||)
    where ||v|| = sqrt(Σ vᵢ²)

    Args:
        a, b: two vectors (any magnitude)
    Returns:
        cosine similarity in range [-1, 1]
    """
    dot    = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _heap_top_k(query_vec: list, doc_vectors: list, k: int) -> list:
    """
    Find the top-K most similar document vectors using a min-heap.

    ALGORITHM:
    ----------
    We maintain a min-heap (priority queue) of size K.
    The smallest score is always at the top (heap[0]).

    For each of the N document vectors:
      1. Compute cosine similarity with query: score = dot(query, doc)
      2. If heap has fewer than K items:
             push (score, doc_index) onto heap
      3. Else if score > heap[0][0]  (beats our current worst):
             replace heap[0] with (score, doc_index)

    After processing all N documents, the heap contains exactly
    the K documents with the highest similarity scores.

    COMPLEXITY:
    -----------
      Brute-force sort:  O(N log N)
      This heap approach: O(N log K)

      For N=5000, K=15:
        Brute-force: 5000 × log(5000) ≈ 60,000 operations
        Heap:        5000 × log(15)   ≈  19,000 operations  ← 3× faster

    WHY A MIN-HEAP (not max-heap)?
    ------------------------------
    Python's heapq is a min-heap: the SMALLEST item is at the root.
    We want to keep the K LARGEST scores, so we store them in a
    min-heap. When a new score beats the WORST in our top-K (heap[0]),
    we evict the worst and insert the new one. This way the heap
    always contains exactly the K best scores seen so far.

    Args:
        query_vec   : TF-IDF vector of the user's query
        doc_vectors : list of all document TF-IDF vectors
        k           : number of top results to return

    Returns:
        list of (score, doc_index) sorted by descending score
    """
    heap = []  # min-heap: each entry is (score, doc_index)

    for doc_idx, doc_vec in enumerate(doc_vectors):
        # Algorithm 2: cosine similarity = dot product (both normalised)
        score = _dot_product(query_vec, doc_vec)

        if len(heap) < k:
            # Heap not full yet — always push
            heapq.heappush(heap, (score, doc_idx))

        elif score > heap[0][0]:
            # New score beats current worst → replace it
            # heapreplace = pop min then push new (faster than two operations)
            heapq.heapreplace(heap, (score, doc_idx))

    # Sort the final K results by descending score
    heap.sort(key=lambda x: x[0], reverse=True)
    return heap


# ── Public search function 

def search(query: str, top_k: int = TOP_K) -> list:
    """
    Search for files whose emphasised content matches the query.

    Full pipeline:
      1. Load resources (vectoriser, vectors, metadata) — cached after first call
      2. Convert query → TF-IDF vector using the same vocabulary as indexing
      3. Find top-K documents using heap-based dot product search
      4. Filter by MIN_SCORE threshold
      5. Return sorted result list with metadata

    Args:
        query  : natural language search string from the user
        top_k  : maximum number of results to return

    Returns:
        list of dicts, each containing:
            name, path, extension, size_kb, modified, score
        sorted by descending similarity score
    """
    _load_resources()

    if not query.strip():
        return []

    # ── Step 1: Vectorise query using TF-IDF
    query_vec = _vectoriser.transform(query)

    # If all zeros → query words not in vocabulary
    if all(x == 0.0 for x in query_vec):
        logger.warning(
            "Query produced a zero vector. "
            "All query terms may be out of vocabulary or stop words. "
            "Try different keywords."
        )
        return []

    # ── Step 2: Heap-based top-K cosine similarity search
    top_hits = _heap_top_k(query_vec, _doc_vectors, top_k)

    # ── Step 3: Build result list
    results = []
    for score, doc_idx in top_hits:
        if score < MIN_SCORE:
            continue
        if doc_idx >= len(_metadata):
            continue
        meta = _metadata[doc_idx].copy()
        meta["score"] = round(float(score), 4)
        results.append(meta)

    return results


if __name__ == "__main__":
    print("Smart File Search — Custom TF-IDF + Cosine Similarity")
    print("=" * 55)
    query = input("Enter search query: ").strip()
    results = search(query)
    if not results:
        print("No results found.")
    else:
        print(f"\nTop {len(results)} results:\n")
        for i, r in enumerate(results, 1):
            print(f"  {i}. [{r['score']:.4f}]  {r['name']}")
            print(f"       {r['path']}\n")
