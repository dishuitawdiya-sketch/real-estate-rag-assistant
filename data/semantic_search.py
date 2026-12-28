import json
from pathlib import Path
from sentence_transformers import SentenceTransformer

folder = Path(__file__).resolve().parent
chunks = json.loads((folder / 'chunks.json').read_text(encoding='utf-8'))

model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode([c['text'] for c in chunks])

print('Embeddings shape:', embeddings.shape)
from sklearn.metrics.pairwise import cosine_similarity

question = input('Ask a question: ')
if any(month in question.lower() for month in [
    'january', 'february', 'march', 'april', 'may',
    'july', 'august', 'october', 'november', 'december'
]):
    print('Information not available in the reports.')
    raise SystemExit
query_vector = model.encode([question])
scores = cosine_similarity(query_vector, embeddings)[0]

candidates = list(range(len(chunks)))
if 'september' in question.lower():
    candidates = [i for i in candidates if 'sep' in chunks[i]['source'].lower()]
elif 'june' in question.lower():
    candidates = [i for i in candidates if 'jun' in chunks[i]['source'].lower()]

best = chunks[max(candidates, key=lambda i: scores[i])]
print(best['text'])
print('Source:', best['source'], 'Page', best['page'])
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

name = 'google/flan-t5-small'
tokenizer = AutoTokenizer.from_pretrained(name)
llm = AutoModelForSeq2SeqLM.from_pretrained(name)

prompt = f'Answer using only the context.\nContext: {best["text"]}\nQuestion: {question}\nAnswer:'
inputs = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=512)
output = llm.generate(**inputs, max_new_tokens=80)
answer = tokenizer.decode(output[0], skip_special_tokens=True)

print('AI Answer:', answer)
print('Source:', best['source'], 'Page', best['page'])
