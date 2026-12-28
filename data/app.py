import json
from pathlib import Path
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

@st.cache_resource
def load():
    folder = Path(__file__).resolve().parent
    chunks = json.loads((folder / 'chunks.json').read_text(encoding='utf-8'))
    encoder = SentenceTransformer('all-MiniLM-L6-v2')
    vectors = encoder.encode([c['text'] for c in chunks])
    tokenizer = AutoTokenizer.from_pretrained('google/flan-t5-small')
    llm = AutoModelForSeq2SeqLM.from_pretrained('google/flan-t5-small')
    return chunks, encoder, vectors, tokenizer, llm

st.title('AI Real Estate Research Assistant')
st.caption('NHB housing price reports: June and September 2026')
question = st.text_input('Ask a question')

if st.button('Get answer') and question.strip():
    q = question.lower()
    if any(m in q for m in ['january', 'february', 'march', 'april', 'may', 'july', 'august', 'october', 'november', 'december']):
        st.warning('Information not available in the reports.')
    else:
        chunks, encoder, vectors, tokenizer, llm = load()
        scores = cosine_similarity(encoder.encode([question]), vectors)[0]
        candidates = list(range(len(chunks)))
        if 'september' in q:
            candidates = [i for i in candidates if 'sep' in chunks[i]['source'].lower()]
        elif 'june' in q:
            candidates = [i for i in candidates if 'jun' in chunks[i]['source'].lower()]
        best = chunks[max(candidates, key=lambda i: scores[i])]
        prompt = f'Answer using only the context.\nContext: {best["text"]}\nQuestion: {question}\nAnswer:'
        inputs = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=512)
        output = llm.generate(**inputs, max_new_tokens=80)
        st.subheader('AI Answer')
        st.write(tokenizer.decode(output[0], skip_special_tokens=True))
        st.write('Source:', best['source'], 'Page', best['page'])
        with st.expander('Retrieved passage'):
            st.write(best['text'])