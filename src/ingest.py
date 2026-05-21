from pypdf import PdfReader
import faiss
import numpy as np
import pickle
import ollama
from src.utils import extract_section, chunk_text
from tqdm import tqdm

def extract_pdf(file_path):
    """
    Extracts from a PDF file.

    Args:
        file_path (str): The path to the PDF file.
    Returns:
        str: The extracted pages from the PDF.
    """
    import os
    cache_file = 'index/pdf_cache.pkl'
    
    # Check if cached extraction exists
    if os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            return pickle.load(f)
    
    reader = PdfReader(file_path)
    pages = []
    current_section = "unknown"

    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if  not text:
            continue
        detected_section = extract_section(text)

        if detected_section:
            current_section = detected_section[0]

        pages.append({
            "page": str(i + 1),
            "section": current_section,
            "text": text.replace("\n", " ")
        })

    # Cache the extraction
    os.makedirs('index', exist_ok=True)
    with open(cache_file, 'wb') as f:
        pickle.dump(pages, f)
    
    return pages

def build_index(pdf_pages):
    import os

    os.makedirs('index', exist_ok=True)

    # Skip if already built
    if os.path.exists('index/faiss.index'):
        print("Index already exists. Skipping ingest.")
        return

    chunks = []
    metadata = []

    for page in pdf_pages:
        page_chunks = chunk_text(page['text'], max_tokens=250, overlap=40)
        for chunk in page_chunks:
            chunk = chunk[:2048]
            chunks.append(chunk)
            metadata.append({
                "page": page['page'],
                "section": page['section'],
                "text": chunk
            })

    print(f"Total chunks: {len(chunks)}")

    # 🔥 BATCH EMBEDDINGS
    BATCH_SIZE = 32
    embeddings = []

    for i in tqdm(range(0, len(chunks), BATCH_SIZE), desc="Embedding batches"):
        batch = chunks[i:i+BATCH_SIZE]
        response = ollama.embeddings(
            model="mxbai-embed-large",
            prompt=batch
        )
        embeddings.extend([e["embedding"] for e in response["embeddings"]])

    embeddings = np.array(embeddings, dtype="float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, 'index/faiss.index')
    pickle.dump(metadata, open('index/metadata.pkl', 'wb'))
    pickle.dump(embeddings, open('index/embeddings.pkl', 'wb'))

    print("✓ Ingestion complete")

    return index, metadata
