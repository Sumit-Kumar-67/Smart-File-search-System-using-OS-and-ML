"""
vectoriser.py
-------------
Custom TF-IDF vectoriser implemented 100% from scratch.
No scikit-learn, no NumPy — pure Python math.

WHAT IS TF-IDF?
===============
TF-IDF (Term Frequency - Inverse Document Frequency) converts text
into a numerical vector. Each position in the vector represents one
word in the vocabulary. The value at that position tells us how
important that word is in this particular document.

FORMULA:
    TF-IDF(word, document) = TF(word, document) × IDF(word)

Where:

    TF(word, doc) = count of word in doc / total words in doc
    → Rewards words that appear frequently in THIS document

    IDF(word) = log( (1 + N) / (1 + df(word)) ) + 1
    → Rewards words that are RARE across ALL documents
    → N   = total number of documents
    → df  = number of documents containing this word
    → The +1 prevents log(0) and ensures IDF ≥ 1

WHY THIS WORKS FOR FILE SEARCH:
--------------------------------
Suppose you search "invoice total amount":
  - "invoice" appears in 3 out of 1000 files → HIGH IDF (rare, specific)
  - "total"   appears in 200 out of 1000 files → MEDIUM IDF
  - "the"     appears in 999 out of 1000 files → VERY LOW IDF (filtered out)

Files that contain "invoice" get a much higher score than files that
just contain common words, making the search very precise.

L2 NORMALISATION:
------------------
After computing TF-IDF values, we divide the whole vector by its length:
    v_norm = v / ||v||    where ||v|| = sqrt(sum(v²))

This ensures all vectors have length 1 (unit vectors).
Then cosine similarity = dot product (much faster to compute).

STEMMING:
---------
We reduce words to their root form before indexing:
  "searching" → "search"
  "invoices"  → "invoic"
  "budgeted"  → "budget"
This means a search for "search" also matches "searching", "searched" etc.
"""

import json
import logging
import math
import re
from collections import Counter, defaultdict

from config import (
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DOC_FREQ,
    TFIDF_MAX_DOC_FREQ,
    VOCAB_FILE,
)

logger = logging.getLogger(__name__)


# Stop words 
# These are so common they carry no meaning — we remove them
STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "is", "was", "are", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "shall",
    "this", "that", "these", "those", "it", "its", "not", "no",
    "as", "if", "so", "up", "out", "about", "into", "through",
    "he", "she", "they", "we", "you", "i", "my", "your", "our",
    "his", "her", "their", "what", "which", "who", "when", "where",
    "how", "all", "each", "more", "also", "can", "just", "than",
    "then", "there", "after", "before", "between", "such", "any",
    "per", "etc", "ie", "eg", "vs", "via", "re",
}


def _stem(word: str) -> str:
    """
    Lightweight suffix stemming — reduces words to approximate root form.
    Simplified Porter Stemmer covering the most common English suffixes.

    Examples:
        "quarterly"  → "quarter"
        "invoices"   → "invoic"
        "searching"  → "search"
        "budgeted"   → "budget"
    """
    if len(word) <= 4:
        return word

    # Ordered list: longer suffixes checked first to avoid partial matches
    rules = [
        ("ational", "ate"),  ("tional",  "tion"), ("ization", "ize"),
        ("isation", "ise"),  ("iveness", "ive"),  ("fulness", "ful"),
        ("ousness", "ous"),  ("nesses",  ""),     ("ements",  ""),
        ("ations",  "ate"),  ("ators",   "ate"),  ("alism",   "al"),
        ("alities", "al"),   ("ement",   ""),     ("ments",   ""),
        ("ation",   "ate"),  ("ator",    "ate"),  ("ness",    ""),
        ("ings",    ""),     ("able",    ""),     ("ible",    ""),
        ("ance",    ""),     ("ence",    ""),     ("less",    ""),
        ("ful",     ""),     ("ous",     ""),     ("ive",     ""),
        ("ize",     ""),     ("ise",     ""),     ("ing",     ""),
        ("edly",    ""),     ("ied",     "y"),    ("ies",     "y"),
        ("ers",     "er"),   ("ed",      ""),     ("ly",      ""),
        ("er",      ""),     ("al",      ""),     ("es",      ""),
        ("s",       ""),
    ]

    for suffix, replacement in rules:
        if word.endswith(suffix):
            root = word[: -len(suffix)] + replacement
            if len(root) >= 3:   # don't over-stem to 1-2 char words
                return root

    return word


def tokenise(text: str) -> list:
    """
    Convert raw text → clean list of stemmed tokens.

    Pipeline:
      1. Lowercase
      2. Remove punctuation (keep letters and digits only)
      3. Split on whitespace
      4. Remove stop words and short tokens (< 2 chars)
      5. Apply suffix stemming
    """
    text   = text.lower()
    text   = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()

    result = []
    for token in tokens:
        if len(token) < 2:
            continue
        if token in STOP_WORDS:
            continue
        result.append(_stem(token))

    return result


# TF-IDF Vectoriser class 

class TFIDFVectoriser:
    """
    Full TF-IDF vectoriser with vocabulary learning and persistence.

    Usage:
        v = TFIDFVectoriser()
        v.fit(list_of_document_strings)    # learn from corpus
        vec = v.transform("some query")    # convert text to vector
        v.save()                           # persist to disk
        v2 = TFIDFVectoriser.load()        # restore from disk
    """

    def __init__(self):
        self.vocabulary  = {}     # word → column index in vector
        self.idf_values  = []     # idf_values[col] = IDF weight for that word
        self.vocab_size  = 0
        self.num_docs    = 0

    # ── fit ───────────────────────────────────────────────────────────────

    def fit(self, documents: list) -> None:
        """
        Learn vocabulary and IDF weights from a list of document strings.

        Steps:
          1. Tokenise every document
          2. Count document frequency (df) — how many docs contain each term
          3. Filter by min/max df thresholds
          4. Keep top TFIDF_MAX_FEATURES terms
          5. Compute IDF for each term

        Args:
            documents: list of text strings (one per file)
        """
        self.num_docs = len(documents)
        logger.info(f"Fitting TF-IDF on {self.num_docs} documents...")

        # Count document frequencies
        doc_freq       = defaultdict(int)
        all_token_lists = []

        for doc_text in documents:
            tokens       = tokenise(doc_text)
            unique_terms = set(tokens)
            for term in unique_terms:
                doc_freq[term] += 1
            all_token_lists.append(tokens)

        # Apply frequency thresholds
        min_df = TFIDF_MIN_DOC_FREQ
        max_df = max(1, int(TFIDF_MAX_DOC_FREQ * self.num_docs))

        filtered = {
            term: df
            for term, df in doc_freq.items()
            if min_df <= df <= max_df and len(term) >= 2
        }

        # Sort by df descending, keep top N
        sorted_terms = sorted(
            filtered.items(),
            key=lambda x: x[1],
            reverse=True
        )[:TFIDF_MAX_FEATURES]

        # Build vocabulary mapping: term → index
        self.vocabulary = {
            term: idx
            for idx, (term, _) in enumerate(sorted_terms)
        }
        self.vocab_size = len(self.vocabulary)

        # Compute IDF for each term
        # IDF(t) = log( (1 + N) / (1 + df(t)) ) + 1
        self.idf_values = [0.0] * self.vocab_size
        for term, idx in self.vocabulary.items():
            df = doc_freq[term]
            self.idf_values[idx] = (
                math.log((1.0 + self.num_docs) / (1.0 + df)) + 1.0
            )

        logger.info(
            f"Vocabulary: {self.vocab_size} terms "
            f"(from {len(doc_freq)} unique tokens after tokenisation)"
        )

    # ── transform 

    def transform(self, text: str) -> list:
        """
        Convert a text string into a TF-IDF vector (list of floats).

        Steps:
          1. Tokenise text
          2. Count raw term frequencies
          3. Compute TF = count / total_tokens
          4. Multiply by precomputed IDF
          5. L2-normalise the vector

        Args:
            text: input string (file content or user query)

        Returns:
            list of vocab_size floats, L2-normalised to unit length
        """
        tokens = tokenise(text)
        if not tokens:
            return [0.0] * self.vocab_size

        # Count raw term frequencies
        term_counts = Counter(tokens)
        total       = len(tokens)

        # Build TF-IDF vector — only fill non-zero entries
        vector = [0.0] * self.vocab_size
        for term, count in term_counts.items():
            if term not in self.vocabulary:
                continue
            idx        = self.vocabulary[term]
            tf         = count / total
            vector[idx] = tf * self.idf_values[idx]

        # L2 normalise: v = v / ||v||
        # ||v|| = sqrt(sum of squares)
        norm = math.sqrt(sum(x * x for x in vector))
        if norm > 0:
            vector = [x / norm for x in vector]

        return vector

    # ── persistence 

    def save(self, path: str = VOCAB_FILE) -> None:
        """Save vocabulary and IDF weights to a JSON file."""
        data = {
            "vocabulary": self.vocabulary,
            "idf_values": self.idf_values,
            "vocab_size": self.vocab_size,
            "num_docs":   self.num_docs,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        logger.info(f"Vectoriser saved → {path}")

    @classmethod
    def load(cls, path: str = VOCAB_FILE) -> "TFIDFVectoriser":
        """Load a previously saved vectoriser from JSON."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        v            = cls()
        v.vocabulary = data["vocabulary"]
        v.idf_values = data["idf_values"]
        v.vocab_size = data["vocab_size"]
        v.num_docs   = data["num_docs"]
        logger.info(
            f"Vectoriser loaded ← {path}  ({v.vocab_size} terms)"
        )
        return v
