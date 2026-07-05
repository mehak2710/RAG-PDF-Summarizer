# RAG PDF Summarizer

A lightweight Retrieval-Augmented Generation (RAG) application that summarizes PDF documents and answers questions about their content. The system combines local vector search with a hosted LLM to produce grounded, context-aware responses.

## Overview

Traditional LLM summarization sends an entire document to the model, which is costly, slow, and limited by context window size. This project instead implements a standard RAG pipeline: the document is split into chunks, embedded, and stored in a vector database. When a user requests a summary or asks a question, only the most relevant chunks are retrieved and passed to the LLM, keeping responses accurate, fast, and grounded in the source document.

## Tech stack

| Component        | Technology                          | Purpose                                      |
|-------------------|--------------------------------------|-----------------------------------------------|
| Frontend / UI     | Streamlit                           | Interactive web interface                     |
| PDF parsing       | pypdf                               | Text extraction from uploaded PDFs            |
| Embeddings        | sentence-transformers (`all-MiniLM-L6-v2`) | Converts text chunks into vector representations |
| Vector database   | FAISS                               | Stores embeddings and performs similarity search |
| LLM inference     | Groq API (LLaMA 3.1 8B Instant)     | Generates summaries and answers               |
| Config management | python-dotenv                       | Loads the Groq API key from a local `.env` file |

## Features

- **PDF text extraction** — reads and extracts text from any uploaded PDF.
- **Chunking with overlap** — splits text into overlapping segments so context isn't lost at chunk boundaries.
- **Vector-based retrieval** — embeds all chunks and stores them in a FAISS index for fast similarity search.
- **Document summarization** — retrieves the most relevant chunks and generates a concise summary via the Groq LLM.
- **Question answering** — accepts free-form questions about the document and answers using only the retrieved context.
- **Grounded responses** — the model is explicitly prompted to state when an answer isn't found in the retrieved context, reducing hallucination.
- **Session-aware caching** — the document is only re-indexed when a new file is uploaded; the embedding model is cached across the session.
- **Secure key handling** — the Groq API key is loaded from a `.env` file and is never hardcoded or exposed in the source code.

## Architecture

```
PDF upload → text extraction → chunking → embedding → FAISS index
                                                              ↓
                                        query → retrieve top-k chunks → Groq LLM → response
```

## Project structure

```
rag-pdf-summarizer/
├── app.py               # Main Streamlit application (RAG pipeline + UI)
├── requirements.txt     # Python dependencies
├── .env                 # Local Groq API key (gitignored, not committed)
└── README.md            # Project documentation
```

## Live demo

🔗 **Live Demo:** [https://rag-pdf-summarizer-s9ed75u7pj4egzvbdcarnf.streamlit.app/]

## How to run

### Prerequisites
- Python 3.9+
- A free Groq API key from [console.groq.com/keys](https://console.groq.com/keys)

### Setup

1. Clone the repository
   ```bash
   git clone <repository-url>
   cd rag-pdf-summarizer
   ```

2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

3. Configure the API key

   Create a `.env` file in the project root (a template is provided in `.env.example`):
   ```
   GROQ_API_KEY=your_groq_api_key_here
   ```

4. Run the app
   ```bash
   streamlit run app.py
   ```

5. Open the local URL Streamlit provides (typically `http://localhost:8501`), upload a PDF, and generate a summary or ask questions.

## Design decisions

- **Local embeddings, hosted generation** — embedding runs locally via `sentence-transformers`, avoiding per-chunk API costs. The Groq API is used only at generation time, where its inference speed is most valuable.
- **No orchestration framework** — the pipeline is implemented manually to keep every step (chunking, embedding, retrieval, prompting) explicit and auditable, rather than abstracted behind a framework.
- **In-memory FAISS index** — sufficient for single-document, single-session use. A production deployment would persist the index or use a managed vector database (e.g., Pinecone, Chroma) to support multiple documents and users.

