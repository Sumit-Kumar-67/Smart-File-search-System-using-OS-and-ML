"""
config.py
---------
Central configuration for the Smart File Search system.
Change ROOT_DIR to the folder you want to index.
"""

import os

#  Paths
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
INDEX_DIR   = os.path.join(BASE_DIR, "index")
META_FILE   = os.path.join(INDEX_DIR, "metadata.json")
VECTORS_NPY = os.path.join(INDEX_DIR, "vectors.txt")   # plain-text vector store
VOCAB_FILE  = os.path.join(INDEX_DIR, "vocabulary.json")

# Scanning 
# Change this to any folder you want to search
ROOT_DIR = os.path.expanduser("your/directory")

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".xlsx", ".csv", ".md"}

EXCLUDED_DIRS = {
    "$Recycle.Bin", "System Volume Information",
    "node_modules", ".git", "__pycache__", "venv", "venv311",
    "AppData", "Windows", "Program Files", "Program Files (x86)"
}

#  Extraction 
# Only emphasised text is extracted (bold, italic, underline, heading, large font)
MAX_CONTENT_CHARS = 1500   # max chars of emphasised text to use per file

#  TF-IDF vectoriser 
TFIDF_MAX_FEATURES = 5000  # vocabulary size (top N most useful terms)
TFIDF_MIN_DOC_FREQ = 1     # ignore terms in fewer than N docs
TFIDF_MAX_DOC_FREQ = 0.85  # ignore terms in more than 85% of docs


TOP_K     = 15
MIN_SCORE = 0.05   # minimum cosine similarity to show a result
