# config.py
import os

from dataclasses import dataclass


@dataclass
class RAGConfig:
    # ========== Qdrant ==========
    # TODO 后续改成本地部署或者远程部署
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY", None)
    # TODO collection_name 或改为常量配置而不是写在这
    collection_name: str = os.getenv("QDRANT_COLLECTION", "financial_docs")
    # bge-small-zh-v1.5 输出 512 维；若换成 bge-large-zh-v1.5 则是 1024
    vector_dim: int = int(os.getenv("VECTOR_DIM", "512"))

    # ========== Embedding ==========
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"
    )
    embedding_device: str = os.getenv("EMBEDDING_DEVICE", "cpu")

    # ========== BM25 ==========
    bm25_index_path: str = os.getenv("BM25_INDEX_PATH", "./data/bm25_index.pkl")

    # ========== Reranker ==========
    reranker_model: str = os.getenv(
        "RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"
    )
    reranker_device: str = os.getenv("RERANKER_DEVICE", "cpu")

    # ========== Chunking ==========
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "600"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    min_chunk_size: int = int(os.getenv("MIN_CHUNK_SIZE", "50"))

    # ========== Retrieval ==========
    search_top_k: int = 20   # 粗召回数量（向量/BM25 各取这么多）
    final_top_k: int = 5     # 最终返回数量

    # ========== Docling ==========
    docling_model_path: str = os.getenv(
        "DOCLING_MODEL_PATH", r"D:\llm\docling\models"
    )
