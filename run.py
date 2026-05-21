import json, csv, asyncio
from tqdm import tqdm
from src.rag import ask

with open('data/queries.json', 'r') as f:
    queries = json.load(f)

async def process_query(query, sem):
    async with sem:
        answer, refs, context = await ask(query['question'])
        return {
            'id': query['query_id'],
            'question': query['question'],
            'context': context,
            'answer': answer,
            'refs': refs
        }

async def main():
    sem = asyncio.Semaphore(2)  # IMPORTANT: Ollama sweet spot
    tasks = [process_query(q, sem) for q in queries]

    results = []
    for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks)):
        results.append(await coro)

    results.sort(key=lambda x: x['id'])

    with open('submission.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['ID','Question','Context','Answer','References'])
        for r in results:
            writer.writerow([
                r['id'], r['question'], r['context'],
                r['answer'], json.dumps(r['refs'])
            ])

    print("✓ submission.csv created")

if __name__ == "__main__":
    asyncio.run(main())
