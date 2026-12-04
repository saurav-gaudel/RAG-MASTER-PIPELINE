# RAG-MASTER-PIPELINE

> A document question-answering pipeline built on retrieval-augmented generation (RAG): hybrid search (FAISS + BM25), query expansion, and cross-encoder reranking over your own documents.

**Status:** Work in progress

## Overview

RAG-MASTER-PIPELINE ingests documents (PDF, DOCX), chunks them into parent/child segments, embeds them, and answers questions by combining:

- **Hybrid retrieval** — dense vector search (FAISS or Pinecone) + BM25 keyword search
- **Query expansion** — generates multiple query variants to improve recall
- **Reranking** — cross-encoder re-scores candidates before they reach the LLM
- **Parent/child chunking** — small chunks for precise retrieval, larger parents for context

An optional Streamlit UI is included.

## Features

-  Document loaders for PDF (`.pdf`) and Word (`.docx`)
-  Parent/child chunking (configurable sizes and overlaps)
-  Hybrid retrieval: FAISS + BM25
-  Query variants for better recall
-  Cross-encoder reranking (`ms-marco-MiniLM-L-6-v2` by default)
-  Configurable LLM + embedding models via OpenAI
-  Local vector store (FAISS) or optional Pinecone backend
-  Conversation memory window
-  Streamlit web UI





