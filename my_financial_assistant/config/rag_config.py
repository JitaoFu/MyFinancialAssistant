
"""RAG 配置中心 - 所有组件的参数统一在此管理"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class RAGConfig:
    """RAG 系统统一配置，修改此处即可全局生效。"""

    # ========== Embedding ==========
    embedding_model: str = "BAAI/bge-large-zh-v1.5"
    embedding_dim: int = 1024

    # ========== Reranker ==========
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_top_k: int = 5

    # ========== Qdrant ==========
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "policy_knowledge"
    qdrant_api_key: Optional[str] = None

    # ========== BM25 ==========
    bm25_weight: float = 0.5

    # ========== 检索参数 ==========
    search_top_k: int = 30        # 粗召回数量（向量 + BM25 各取这么多）
    rrf_k: float = 60.0           # RRF 融合常数
    rerank_top_k: int = 5         # 重排后最终返回数量

    # ========== 切分参数（默认 fallback） ==========
    chunk_size: int = 512
    chunk_overlap: int = 64

    # ========== 批处理 ==========
    batch_size: int = 32

    # ========== 默认文档类型 ==========
    default_doc_type: str = "policy"