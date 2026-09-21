# config.py
import os

from dataclasses import dataclass

# 本项目模型全部预下载到本地缓存，默认禁止 HuggingFace 联网检查——
# 无代理环境下每次 HEAD 请求要 20s+ 超时并重试 5 次，会把模型加载卡死。
# 需要联网下载新模型时，运行前显式设 HF_HUB_OFFLINE=0 覆盖。
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _default_device() -> str:
    """自动选择计算设备：有可用 CUDA GPU 用 cuda，否则回退 cpu。

    环境变量 EMBEDDING_DEVICE / RERANKER_DEVICE 仍可覆盖本默认值，
    例如强制 CPU：EMBEDDING_DEVICE=cpu。
    """
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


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
    embedding_device: str = os.getenv("EMBEDDING_DEVICE", _default_device())

    # ========== BM25 ==========
    bm25_index_path: str = os.getenv("BM25_INDEX_PATH", "./data/bm25_index.pkl")

    # ========== Reranker ==========
    reranker_model: str = os.getenv(
        "RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"
    )
    reranker_device: str = os.getenv("RERANKER_DEVICE", _default_device())

    # ========== Chunking ==========
    # 评测扫描结论（docs/rag_iteration_roadmap.md）：hybrid 生产模式下 400 最优
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "400"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    min_chunk_size: int = int(os.getenv("MIN_CHUNK_SIZE", "50"))

    # ========== Retrieval ==========
    search_top_k: int = 20   # 粗召回数量（向量/BM25 各取这么多）
    final_top_k: int = 5     # 最终返回数量

    # ========== Docling ==========
    docling_model_path: str = os.getenv(
        "DOCLING_MODEL_PATH", r"D:\llm\docling\models"
    )
