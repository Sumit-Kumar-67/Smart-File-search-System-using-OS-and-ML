# Smart File Search

Semantic file search using **custom TF-IDF vectorisation** and **cosine similarity search** — no FAISS, no sentence-transformers, no scikit-learn. Every algorithm written from scratch in pure Python.

---

## How it works

### What text is indexed
Only **emphasised text** is extracted from each file:
- **Bold**, *italic*, underlined text
- Larger-than-body font (headings/titles)
- Highlighted or coloured text
- Heading-style paragraphs

Body text is ignored. This makes vectors smaller, faster, and more precise.

### Algorithm 1 — TF-IDF Vectorisation (`vectoriser.py`)
Converts text to a numerical vector where each dimension = one vocabulary word.


TF-IDF(word, doc) = TF(word, doc) × IDF(word)

TF  = count of word in doc / total words in doc
IDF = log( (1 + N) / (1 + df) ) + 1


### Algorithm 2 — Cosine Similarity (`searcher.py`)
Since all vectors are L2-normalised:

cosine_similarity(A, B) = A · B = Σ Aᵢ × Bᵢ


### Algorithm 3 — Heap Top-K (`searcher.py`)
Uses a min-heap of size K to find top results in O(N log K) time instead of O(N log N).

---

## Setup

powershell
# Create virtual environment with Python 3.11
py -3.11 -m venv venv311
venv311\Scripts\activate

# Install dependencies
pip install -r requirements.txt


---

## Usage

**Step 1** — Set your folder in `config.py`:
python
ROOT_DIR = r"C:\Users\YourName\Documents"


**Step 2** — Build the index:
powershell
python indexer.py


**Step 3** — Launch the app:
powershell
python app.py


---

## Project structure


SmartFileSearch/
├── config.py       — central settings (ROOT_DIR, thresholds, paths)
├── scanner.py      — OS file system scanning (os.walk, os.stat)
├── extractor.py    — emphasised text extraction per file format
├── vectoriser.py   — TF-IDF algorithm from scratch
├── indexer.py      — offline indexing pipeline
├── searcher.py     — cosine similarity + heap top-K search
├── app.py          — Tkinter desktop GUI
├── requirements.txt
└── index/          — auto-created
    ├── vectors.txt     — plain-text TF-IDF vector store
    ├── vocabulary.json — learned TF-IDF vocabulary and IDF weights
    └── metadata.json   — file metadata (path, name, size, modified)


---

## Supported file formats

| Format | Emphasised text detected |
|--------|--------------------------|
| `.pdf`  | Bold/italic spans, larger font, coloured text |
| `.docx` | Bold/italic/underline runs, heading styles, highlight, colour |
| `.xlsx` | Bold/italic/underline cells, coloured font, filled background |
| `.txt`  | ALL CAPS lines, short title-like lines |
| `.csv`  | Header row + first 3 data rows |
| `.md`   | `#` headings, `**bold**`, `*italic*` |
