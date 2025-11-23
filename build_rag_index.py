# build_rag_index.py

import os
from agent.rag.retrieval import RAGRetriever

DOCS_PATH = "docs"
INDEX_PATH = "retriever_index"

os.makedirs(INDEX_PATH, exist_ok=True)

# Initialize retriever with docs folder and index path
# RAGRetriever implementation expects docs_path; if it supports index_path, pass it.
try:
    retriever = RAGRetriever(index_path=INDEX_PATH, docs_path=DOCS_PATH)
except TypeError:
    # fallback if constructor signature differs
    retriever = RAGRetriever(docs_path=DOCS_PATH)

# Build/load docs and index
if hasattr(retriever, "_load_docs"):
    retriever._load_docs()
if hasattr(retriever, "_build_index"):
    retriever._build_index()

print(f"RAG index created at {INDEX_PATH}")
print(f"Loaded {len(retriever.chunks)} chunks from docs.")
