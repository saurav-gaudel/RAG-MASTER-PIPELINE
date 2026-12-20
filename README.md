# RAG-MASTER-PIPELINE
# https://rag-master-app.streamlit.app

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

The five advanced techniques:

1. Hybrid Retrieval  → src/retrieval.py

The problem: vector search understands meaning but is weak on exact strings. Ask for "SOC 2" or "TN-SUP-2024" and semantic search can drift to vaguely related text. Keyword search has the opposite strength and the opposite weakness.
The fix: run both, then merge.
Vector search (FAISS/Pinecone) finds chunks that mean the same thing.
BM25 keyword search (rank_bm25) finds chunks containing the same words.
The two ranked lists are merged with Reciprocal Rank Fusion (RRF): each document scores 1 / (60 + its position) in every list it appears in, and the scores are summed. A chunk that both methods like rises to the top. RRF needs no score calibration between the two systems, which is exactly why it is the standard choice.

2. Multi-Query Retrieval  → src/retrieval.py

The problem: one question is one phrasing, and one phrasing can miss the document.
The fix: ask the LLM to rewrite the question a few different ways and search with all of them.
"What is the refund policy?"
    → "How do refunds work at TechNova?"
    → "money back guarantee terms"
    → "Can I get my money back after cancelling?"

As a bonus, the rewriting prompt also receives the conversation history, which is what turns a vague follow-up ("does it apply to enterprise customers?") into a standalone, searchable query.


3. Parent-Child Retrieval  → src/chunking.py + src/retrieval.py

The problem: chunk size is a trade-off. Small chunks are found accurately but contain too little to answer from. Large chunks answer well but match imprecisely, because one embedding has to represent several different ideas.
The fix: stop choosing. Use both.
.Documents are split into large parent chunks (~1600 characters).
.Each parent is split again into small child chunks (~400 characters).
.Only children are embedded and searched — that keeps retrieval sharp.
.Each child stores its parent_id, so once a child matches we hand the parent to the LLM — that keeps the context complete.

child "Refunds are issued to the original payment method"   ← matched the search
parent "5. REFUND POLICY  Customers on monthly self-service plans may request a
        full refund within 30 days ... Enterprise contracts are not covered ..."  ← sent to the LLM


If two children from the same parent both match, they collapse into one parent, so the same text is never sent twice.

4. Cross-Encoder Reranking  → src/reranking.py
The problem: retrieval compares the question vector and the chunk vector, which were created separately. That is fast enough to search thousands of chunks, but it is only an approximation of relevance.
The fix: a cross-encoder reads the question and the chunk together and scores how well that chunk answers that question. It is much more accurate and much slower — so we use it in the classic two-stage pattern:
fast retrieval → ~10 candidates → slow accurate reranker → best 4

The model (cross-encoder/ms-marco-MiniLM-L-6-v2) runs locally on your CPU and is downloaded automatically the first time you ask a question. No API cost. If it cannot be loaded, the app falls back to a simple keyword reranker — see Running without PyTorch at all.
Real scores from the sample documents, for the question "Does the 30 day refund policy apply to enterprise customers?":
 5.14  technova_support_policy.txt - Section: REFUND POLICY
 1.91  technova_support_policy.txt - Section: HOW TO REQUEST A REFUND
-3.61  technova_support_policy.txt - Section: TECHNOVA CUSTOMER SUPPORT POLICY
-8.41  technova_security_policy.docx - Section: Password Policy   ← dropped by refinement

5. Context Refinement  → src/refinement.py

The problem: retrieval always returns its top N, even when some of them are junk. Junk in the prompt makes the model more likely to invent an answer, and long prompts are slower and more expensive.
The fix: three small, readable steps.
Drop irrelevant chunks — anything the cross-encoder scored below MIN_RERANK_SCORE (default -4.0) is thrown away.
Respect a context budget — keep adding chunks until MAX_CONTEXT_CHARS (default 8000, roughly 2000 tokens) is reached. Because the list is already sorted best-first, the least useful text is what gets cut.
Format with sources — each surviving chunk is numbered and labelled, so the prompt can ask the model to cite [1] and [2].
This is intentionally not a full contextual-compression framework. The goal is to make the idea obvious.






