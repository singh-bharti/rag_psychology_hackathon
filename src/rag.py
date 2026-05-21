import faiss, pickle, numpy as np
import ollama
import asyncio
from src.utils import keyword_filter
from functools import lru_cache

index = faiss.read_index('index/faiss.index')
metadata = pickle.load(open('index/metadata.pkl', 'rb'))

@lru_cache(maxsize=1000)
def embed_query_cached(text):
    text = text[:2048]
    response = ollama.embeddings(
        model="mxbai-embed-large",
        prompt=text
    )
    return np.array(response['embedding'], dtype="float32")

async def embed_query(text):
    return await asyncio.to_thread(embed_query_cached, text)

async def ask(question, top_k=4):
    query_emb = await embed_query(question)

    _, I = index.search(query_emb.reshape(1, -1), top_k)
    chunks = [metadata[i] for i in I[0]]
    chunks = keyword_filter(chunks, question)

    context = "\n\n".join(c['text'][:350] for c in chunks)

    prompt = f"""Answer ONLY from context.
If not found, say "Not found in the textbook."

Context:
{context}

Question: {question}

Answer:"""

    response = await asyncio.to_thread(
        ollama.chat,
        model="gemma2:2b",
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0, "num_predict": 60}
    )

    answer = response['message']['content']
    refs = {
        "sections": list(set(c['section'] for c in chunks)),
        "pages": list(set(c['page'] for c in chunks))
    }

    return answer, refs, context

