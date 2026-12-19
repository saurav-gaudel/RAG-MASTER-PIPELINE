import os 
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

def get_int(name: str, default: int = 0) -> int:
    """Get an integer value from environment variables."""
    raw_value = os.getenv(name, str(default))
    if raw_value is None or raw_value.strip() == "":
        return default
    try:
        return int(raw_value)
    except ValueError:
        print(f"[config] {name}={raw_value} is not a number. Using default value: {default}")
        return default

#Defining root directory of the project
PROJECT_ROOT = Path(__file__).resolve().parent

DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"
FAISS_DIR = PROJECT_ROOT / VECTORSTORE_DIR / "faiss"

DOC_STORE_PATH = VECTORSTORE_DIR / "doc_store.json"

#GOOGLE MODELS
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite").strip().lower()
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
LLM_TEMPERATURE = 0  

#FAISS CONFIG
VECTOR_DB = os.getenv("VECTOR_DB", "faiss").strip().lower()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "")

#chunking config
PARENT_CHUNK_SIZE = get_int("PARENT_CHUNK_SIZE", 1800)
PARENT_CHUNK_OVERLAP = get_int("PARENT_CHUNK_OVERLAP", 200)
CHILD_CHUNK_SIZE = get_int("CHILD_CHUNK_SIZE", 500)
CHILD_CHUNK_OVERLAP = get_int("CHILD_CHUNK_OVERLAP", 50)

#RETRIEVAL CONFIG
NUM_QUERY_VARIANTS = get_int("NUM_QUERY_VARIANTS", 3)
VECTOR_TOP_K = get_int("VECTOR_TOP_K", 6)
BM25_TOP_K = get_int("BM25_TOP_K", 6)

HYBRID_TOP_K =get_int("HYBRID_TOP_K", 8)
RERANK_TOP_K = get_int("RERANK_TOP_K", 5)

MIN_RERANK_SCORE = float(get_int("MIN_RERANK_SCORE", "-4"))
MAX_CONTENT_CHARS = get_int("MAX_CONTENT_CHARS", 8000)

RERANKER = os.getenv("RERANKER", "cross-encoder/ms-marco-MiniLM-L-6-v2").strip().lower()

CROSS_ENCODER_MODEL = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2").strip().lower()

MEMORY_WINDOW_SIZE= get_int("MEMORY_WINDOW_SIZE", 4)


def check_google_api_key() -> None:
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is not set. Please set it in your environment variables.")


def check_pinecone_config() -> None:
    if not PINECONE_API_KEY:
        raise ValueError("PINECONE_API_KEY is not set. Please set it in your environment variables.")
    if not PINECONE_INDEX_NAME:
        raise ValueError("PINECONE_INDEX_NAME is not set. Please set it in your environment variables.")

def describe_setting() -> dict:
    return {
        "chat_model": GEMINI_CHAT_MODEL,
        "embedding_model": GEMINI_EMBEDDING_MODEL,
        "vector_db": VECTOR_DB,
        "parent_chunk_size": PARENT_CHUNK_SIZE,
        "parent_chunk_overlap": PARENT_CHUNK_OVERLAP,
        "child_chunk_size": CHILD_CHUNK_SIZE,
        "child_chunk_overlap": CHILD_CHUNK_OVERLAP,
    }


    
