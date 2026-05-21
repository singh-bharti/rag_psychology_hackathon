# Psychology RAG System - Hackathon Project

A high-performance Retrieval-Augmented Generation (RAG) system for answering psychology textbook questions using FAISS vector search and Ollama LLMs.

## Features

- **Fast PDF Processing**: Extracts and caches 751 pages from psychology textbook
- **Vector Search**: FAISS-powered semantic search with mxbai-embed-large embeddings
- **Async Processing**: Parallel query processing with asyncio for 10x speedup
- **Smart Chunking**: Optimized text chunking with overlap for better context retrieval
- **Section Tracking**: Maintains chapter/section metadata for proper citations
- **Response Generation**: Uses Ollama's gemma2:2b model for fast, accurate answers

## Prerequisites

- **Python**: 3.10 or higher
- **Ollama**: Installed and running locally
- **System Memory**: At least 8GB RAM recommended
- **Storage**: ~3GB for models and index

##  Installation

### 1. Install Ollama

```bash
# Linux/macOS
curl -fsSL https://ollama.com/install.sh | sh

# Start Ollama service
ollama serve
```

### 2. Pull Required Models

```bash
# Embedding model (1024 dimensions, ~669 MB)
ollama pull mxbai-embed-large

# LLM for answer generation (~1.6 GB)
ollama pull gemma2:2b
```

### 3. Install Python Dependencies

```bash
# Clone/navigate to project directory
cd rag_psychology_hackathon

# Install requirements
pip3 install -r requirements.txt
```

**Dependencies:**
- `pypdf` - PDF text extraction
- `faiss-cpu` - Vector similarity search
- `ollama` - LLM API client
- `numpy` - Numerical operations
- `pandas` - Data manipulation
- `tqdm` - Progress bars

## Project Structure

```
rag_psychology_hackathon/
├── data/
│   ├── psychology.pdf         # Source textbook
│   └── queries.json           # Input questions
├── index/
│   ├── faiss.index            # Vector index (generated)
│   ├── metadata.pkl           # Chunk metadata (generated)
│   └── pdf_cache.pkl          # Cached PDF extraction (generated)
├── src/
│   ├── ingest.py             # PDF processing & indexing
│   ├── rag.py                # RAG query engine
│   └── utils.py              # Helper functions
├── run.py                    # Main execution script
├── submission.csv            # Output file (generated)
└── requirements.txt          # Python dependencies
```

## Configuration

### Chunk Size Settings
Edit `src/utils.py`:
```python
def chunk_text(text, max_tokens=250, overlap=50):
    # Adjust max_tokens based on your needs
    # 250 tokens = ~1000 characters (safe for mxbai-embed-large)
```

### Concurrency Settings
Edit `run.py`:
```python
sem = asyncio.Semaphore(2)  # Adjust based on your CPU/memory
```

### Model Selection
Edit `src/rag.py` and `src/ingest.py`:
```python
# Embedding model (must match in both files)
model="mxbai-embed-large"

# Generation model
model="gemma2:2b"
```

## Usage

### Step 1: Build the Index

**First time setup** (processes all 751 pages, takes ~2-3 hours):
```bash
python3 -c "from src.ingest import extract_pdf, build_index; pages = extract_pdf('data/psychology.pdf'); build_index(pages)"
```

**Quick testing** (50 pages only, ~10-15 minutes):
```bash
python3 -c "from src.ingest import extract_pdf, build_index; pages = extract_pdf('data/psychology.pdf')[:50]; build_index(pages)"
```

### Step 2: Run Queries

```bash
python3 run.py
```

This will:
1. Load the FAISS index and metadata
2. Read queries from `data/queries.json`
3. Process queries asynchronously (2 concurrent requests)
4. Generate `submission.csv` with answers

### Step 3: Check Results

```bash
cat submission.csv
# or
python3 -c "import pandas as pd; df = pd.read_csv('submission.csv'); print(df.head())"
```

## Troubleshooting

### Error: "model not found"
```bash
# Ensure models are installed
ollama list
ollama pull mxbai-embed-large
ollama pull gemma2:2b
```

### Error: "context length exceeds limit"
- Text chunks are too large
- Reduce `max_tokens` in `src/utils.py`
- Current safe value: 250 tokens

### Error: "AssertionError in FAISS search"
- Embedding dimension mismatch
- Rebuild index with correct model:
```bash
rm -f index/faiss.index index/metadata.pkl
# Re-run index building
```

### Slow Processing
1. **Increase concurrency**: Edit `asyncio.Semaphore(2)` → `Semaphore(4)` in `run.py`
2. **Use GPU**: Install `faiss-gpu` instead of `faiss-cpu`
3. **Reduce chunks**: Process fewer pages for testing

### Out of Memory
1. Reduce concurrent requests: `Semaphore(2)` → `Semaphore(1)`
2. Process fewer pages at a time
3. Clear cache: `rm -rf index/pdf_cache.pkl`

## Query Format

Input (`data/queries.json`):
```json
[
  {
    "query_id": 1,
    "question": "What is classical conditioning?"
  }
]
```

Output (`submission.csv`):
```csv
ID,Question,Context,Answer,References
1,"What is...","[Context from textbook]","Classical conditioning...","{'sections': ['6.2 Classical Conditioning'], 'pages': ['183']}"
```

## Key Optimizations

1. **PDF Caching**: Extracted text cached to avoid re-processing
2. **Async I/O**: Non-blocking API calls with asyncio
3. **Embedding Cache**: LRU cache prevents duplicate embeddings
4. **Parallel Workers**: ThreadPoolExecutor for index building
5. **Smart Truncation**: Prevents context length errors
6. **Reduced Chunk Size**: 250 tokens for faster processing

## Development Notes

### Adding New Models

1. Pull the model: `ollama pull <model-name>`
2. Update `src/rag.py` and `src/ingest.py`
3. Rebuild index if changing embedding model

### Changing Chunk Strategy

Edit `src/utils.py`:
```python
# Semantic chunking by sentences
def chunk_by_sentences(text, max_sentences=10):
    sentences = text.split('.')
    # Your logic here
```

### Custom Post-Processing

Edit `run.py` after results generation:
```python
# Filter or transform results
results = [r for r in results if len(r['answer']) > 50]
```
---

**Built for: Psychology RAG Hackathon 2025**
