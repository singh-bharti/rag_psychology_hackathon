import re

SECTION_PATTERN = re.compile(r'^(\d+(\.\d+)*\s+[A-Z][A-Za-z, \-]{3,})$')

def chunk_text(text, max_tokens=250, overlap=50, top_k=4):
    """
    Chunks text into smaller pieces based on token limits.

    Args:
        text (str): The text to be chunked.
        max_tokens (int): Maximum number of tokens per chunk.
        overlap (int): Number of overlapping tokens between chunks.

    Returns:
        list: A list of text chunks.
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_tokens, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += max_tokens - overlap
    return chunks

def extract_section(page_text):
    sections = []
    lines = page_text.split('\n')

    for line in lines:
        match = SECTION_PATTERN.match(line.strip())
        if match:
            sections.append(match.group(0))
    return sections

def keyword_filter(chunks, question):
    keyword = set(question.lower().split())
    filtered = []

    for c in chunks:
        if any(k in c['text'].lower() for k in keyword):
            filtered.append(c)
    return filtered if filtered else chunks