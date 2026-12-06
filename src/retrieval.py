import logging
import re
from typing import Dict, List

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStore

import config
from llm_client import get_chat_model

logger = logging.getLogger(__name__)


MULTI_QUERY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You rewrite search queries for a document search engine.\n"
            "Given a user question, write {num_variants} alternative versions "
            "of it that use different wording or synonyms but keep the same "
            "meaning.\n"
            "If conversation history is given, make each version standalone by "
            "replacing words like 'it' or 'that policy' with the real subject.\n"
            "Return one query per line. No numbering, no extra text.",
        ),
        (
            "human",
            "Conversation history:\n{history}\n\nUser question: {question}",
        ),
    ]    
)


def generate_query_variants(question: str, history: str = "") -> List[str]:
    """
    Ask the LLM to rewrite the question in a few different ways.
    """
    chain = MULTI_QUERY_PROMPT | get_chat_model() | StrOutputParser()
    
    try:
        raw_output = chain.invoke({
            "num_variants": config.NUM_QUERY_VARIANTS,
            "history": history or "(none)",
            "question": question
        })
    except Exception as error:
        logger.warning("Query generation failed, using original query only: %s", error)
        return [question]

    # Clean up the model's output (remove numbers, bullets, blank lines)
    lines = raw_output.strip().split("\n")
    variants = [question]  # Always include the original first
    
    for line in lines:
        # Remove leading bullets, numbers, and whitespace
        clean_line = re.sub(r"^\s*(\d+[\.\)]|[-*])\s*", "", line).strip()
        if clean_line and clean_line not in variants:
            variants.append(clean_line)
            
    # Limit to the requested number of variants (including the original)
    return variants[:config.NUM_QUERY_VARIANTS]


def build_keyword_retriever(children: List[Document]) -> BM25Retriever:
    """
    Build a BM25 keyword retriever over the child chunks.
    """
    return BM25Retriever.from_documents(children, k=config.BM25_TOP_K)


def search_vector_store(store: VectorStore, query: str, k: int) -> List[Document]:
    """
    Run one semantic (meaning-based) search against the vector database.
    """
    try:
        return store.similarity_search(query, k=k)
    except Exception as error:
        logger.warning("Vector search failed for query '%s': %s", query, error)
        return []


def search_keywords(retriever: BM25Retriever, query: str) -> List[Document]:
    """
    Run one keyword (BM25) search over the child chunks.
    """
    try:
        return retriever.invoke(query)
    except Exception as error:
        logger.warning("BM25 search failed for query '%s': %s", query, error)
        return []


def fuse_results(ranked_list: List[List[Document]], top_k: int) -> List[Document]:
    """
    Merge several result lists into one, using Reciprocal Rank Fusion (RRF).
    """
    rrf_scores = {}
    doc_map = {}  # Keeps track of unique documents by their chunk_id or text

    for results in ranked_list:
        for rank, doc in enumerate(results):
            # Use chunk_id if available, otherwise fall back to the first 100 chars
            doc_id = doc.metadata.get("chunk_id", doc.page_content[:100])
            
            if doc_id not in doc_map:
                doc_map[doc_id] = doc
                rrf_scores[doc_id] = 0.0
                
            # RRF formula: 1 / (60 + rank)
            rrf_scores[doc_id] += 1.0 / (60 + rank)

    # Sort by score descending
    sorted_doc_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
    
    # Return the top_k documents
    return [doc_map[doc_id] for doc_id in sorted_doc_ids[:top_k]]


def hybrid_retrieve(
        queries: List[str],
        store: VectorStore,
        keyword_retriever: BM25Retriever,
) -> List[Document]:
    """
    Run every query through both search methods and fuse the results.
    """
    all_ranked_lists = []
    
    for query in queries:
        # 1. Semantic search
        vector_results = search_vector_store(store, query, k=config.VECTOR_TOP_K)
        all_ranked_lists.append(vector_results)
        
        # 2. Keyword search
        keyword_results = search_keywords(keyword_retriever, query)
        all_ranked_lists.append(keyword_results)
        
    # Merge all lists using RRF
    return fuse_results(all_ranked_lists, top_k=config.HYBRID_TOP_K)


def record_parent(
        children: List[Document],
        parent_lookup: Dict[str, Document],
) -> List[Document]:
    """
    Replace each retrieved child chunk with the larger parent chunk it came from.
    """
    parents = []
    seen_parent_ids = set()
    
    for child in children:
        parent_id = child.metadata.get("parent_id")
        if not parent_id:
            continue
            
        if parent_id not in seen_parent_ids and parent_id in parent_lookup:
            parents.append(parent_lookup[parent_id])
            seen_parent_ids.add(parent_id)
            
    return parents