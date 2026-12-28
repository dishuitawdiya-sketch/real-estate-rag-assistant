from pathlib import Path
from pypdf import PdfReader

folder = Path(__file__).resolve().parent
documents = []

for pdf in folder.glob('*.pdf'):
    reader = PdfReader(pdf)
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text and text.strip():
            documents.append({
                'source': pdf.name,
                'page': number,
                'text': text
            })

print('Pages loaded:', len(documents))
for doc in documents:
    print(doc['source'], 'Page', doc['page'])
print('PDF files found:')
for pdf in folder.glob('*.pdf'):
    print(pdf.name)

chunks = []

for doc in documents:
    words = doc['text'].split()
    for start in range(0, len(words), 90):
        chunks.append({
            'text': ' '.join(words[start:start+120]),
            'source': doc['source'],
            'page': doc['page']
        })

print('Total chunks:', len(chunks))

import json

with open(folder / 'chunks.json', 'w', encoding='utf-8') as f:
    json.dump(chunks, f, indent=2, ensure_ascii=False)

print('Chunks saved successfully')
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

vectorizer = TfidfVectorizer()
vectors = vectorizer.fit_transform([c['text'] for c in chunks])

question = input('Ask a question: ')
query_vector = vectorizer.transform([question])
scores = cosine_similarity(query_vector, vectors)[0]
candidates = list(range(len(chunks)))
if 'september' in question.lower():
    candidates = [i for i in candidates if 'sep' in chunks[i]['source'].lower()]
elif 'june' in question.lower():
    candidates = [i for i in candidates if 'jun' in chunks[i]['source'].lower()]

if candidates:
    best = chunks[max(candidates, key=lambda i: scores[i])]
    print(best['text'])
    print('Source:', best['source'], 'Page', best['page'])
else:
    print('Information not available in the reports.')