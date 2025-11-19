"""
RAG Pipeline
-----------------------------
Handles:
- Embedding loading (cached)
- FAISS index loading / caching
- Retriever setup for Employee or Employer
"""

import os
import pickle
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
#from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings

# ==============================
# CONFIGURATION
# ==============================
load_dotenv()

FAISS_DIR = "faiss_index"
EMBEDDING_MODEL = "sentence-transformers/multi-qa-mpnet-base-dot-v1"

# Make sure directory exists
os.makedirs(FAISS_DIR, exist_ok=True)

# ==============================
# GLOBAL MODEL CACHE
# ==============================
_embeddings = None
_faiss_cache = {}

def get_embeddings():
    """
    Load and cache the embedding model only once (for performance).
    """
    global _embeddings
    if _embeddings is None:
        print(f"[🔤] Loading embedding model ({EMBEDDING_MODEL})...")
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        print("✅ Embedding model loaded successfully.")
    return _embeddings


# ==============================
# FAISS Loader (cached)
# ==============================
def build_or_load_faiss(user_type: str):
    """
    Loads an existing FAISS index for employee/employer.
    Uses in-memory cache for speed.
    """
    if user_type not in ["employee", "employer"]:
        raise ValueError("❌ Invalid user_type. Must be 'employee' or 'employer'")

    # If already loaded in memory → reuse it
    if user_type in _faiss_cache:
        return _faiss_cache[user_type]

    index_path = os.path.join(FAISS_DIR, f"{user_type}_index")

    # Ensure FAISS index exists
    if not os.path.exists(index_path):
        raise FileNotFoundError(
            f"❌ No FAISS index found for '{user_type}'. Please create it first using build_faiss_index.py"
        )

    print(f"[📂] Loading FAISS index for '{user_type}' from {index_path} ...")
    vectorstore = FAISS.load_local(
        index_path,
        embeddings=get_embeddings(),
        allow_dangerous_deserialization=True
    )

    # Cache it for future calls (so it doesn’t reload each time)
    _faiss_cache[user_type] = vectorstore
    print(f"✅ FAISS index for '{user_type}' loaded and cached.")
    return vectorstore


# ==============================
# Retriever Factory
# ==============================
def get_retriever(user_type: str):
    """
    Returns a retriever that fetches top 3 relevant chunks.
    """
    vectorstore = build_or_load_faiss(user_type)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    return retriever
