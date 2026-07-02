"""
RAG PDF Summarizer
------------------
Upload a PDF -> chunk it -> embed chunks -> store in FAISS (vector DB)
-> retrieve relevant chunks -> summarize / answer questions using Groq LLM.
"""

import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from groq import Groq

# ---------- CONFIG ----------
load_dotenv()  # reads GROQ_API_KEY from a local .env file

CHUNK_SIZE = 800       # characters per chunk
CHUNK_OVERLAP = 100
TOP_K = 4              # chunks to retrieve
EMBED_MODEL = "all-MiniLM-L6-v2"
GROQ_MODEL = "llama-3.1-8b-instant"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="RAG PDF Summarizer", page_icon="📄")
st.title("📄 RAG PDF Summarizer")

# ---------- HELPERS ----------

@st.cache_resource
def load_embedder():
    return SentenceTransformer(EMBED_MODEL)


def extract_text(pdf_file) -> str:
    reader = PdfReader(pdf_file)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def chunk_text(text: str, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return [c.strip() for c in chunks if c.strip()]


def build_vector_store(chunks, embedder):
    embeddings = embedder.encode(chunks, show_progress_bar=False)
    embeddings = np.array(embeddings).astype("float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index, embeddings


def retrieve(query, index, chunks, embedder, k=TOP_K):
    q_emb = embedder.encode([query]).astype("float32")
    _, indices = index.search(q_emb, k)
    return [chunks[i] for i in indices[0]]


def ask_groq(context, question, api_key):
    client = Groq(api_key=api_key)
    prompt = f"""Use the context below to answer the question.
If the answer isn't in the context, say so.

Context:
{context}

Question: {question}

Answer:"""
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return response.choices[0].message.content


# ---------- UI ----------

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found. Add it to a .env file in the project root (see .env.example).")
    st.stop()

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    if "index" not in st.session_state or st.session_state.get("file_name") != uploaded_file.name:
        with st.spinner("Reading and indexing PDF..."):
            text = extract_text(uploaded_file)
            chunks = chunk_text(text)
            embedder = load_embedder()
            index, _ = build_vector_store(chunks, embedder)

            st.session_state.chunks = chunks
            st.session_state.index = index
            st.session_state.embedder = embedder
            st.session_state.file_name = uploaded_file.name
        st.success(f"Indexed {len(chunks)} chunks from {uploaded_file.name}")

    st.subheader("Summarize the document")
    if st.button("Generate Summary"):
        with st.spinner("Retrieving key chunks and summarizing..."):
            top_chunks = retrieve("Summarize the main points of this document",
                                   st.session_state.index,
                                   st.session_state.chunks,
                                   st.session_state.embedder)
            context = "\n\n".join(top_chunks)
            summary = ask_groq(context, "Summarize this document in a few clear paragraphs.", GROQ_API_KEY)
        st.write(summary)

    st.subheader("Ask a question about the PDF")
    question = st.text_input("Your question")
    if question and st.button("Get Answer"):
        with st.spinner("Retrieving relevant chunks..."):
            top_chunks = retrieve(question, st.session_state.index,
                                   st.session_state.chunks, st.session_state.embedder)
            context = "\n\n".join(top_chunks)
            answer = ask_groq(context, question, GROQ_API_KEY)
        st.write(answer)

else:
    st.info("Upload a PDF to get started.")