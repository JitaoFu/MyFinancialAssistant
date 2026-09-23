"""Embedding 模型 - 基于 sentence-transformers + BGE 中文模型"""
import logging
from typing import List
from functools import lru_cache
import numpy as np
import threading

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """BGE 中文向量化模型封装。

    bge-small-zh-v1.5  -> 512 维
    bge-base-zh-v1.5   -> 768 维
    bge-large-zh-v1.5  -> 1024 维
    """

    def __init__(
            self,
            model_name: str = "BAAI/bge-small-zh-v1.5",
            device: str = "cpu",
    ):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "请安装 sentence-transformers: pip install sentence-transformers"
            )

        logger.info(f"正在加载 Embedding 模型: {model_name} (device={device}) ...")
        self._model = SentenceTransformer(model_name, device=device)
        # 与 Reranker 同理：底层 HF tokenizer 不是线程安全的，并发 encode 可能抛
        # "RuntimeError: Already borrowed"，加锁串行化
        self._lock = threading.Lock()
        self.model_name = model_name
        self.device = device
        self.dim = self._model.get_sentence_embedding_dimension()
        logger.info(f"Embedding 模型加载完成: {model_name}, dim={self.dim}")

    def encode(self, texts: List[str]) -> np.ndarray:
        """批量编码文本为归一化向量。"""
        if not texts:
            return np.array([]).reshape(0, self.dim)

        with self._lock:
            embeddings = self._model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        return np.array(embeddings)

    def encode_batch(
            self, texts: List[str], batch_size: int = 32
    ) -> np.ndarray:
        """分批编码（处理大批量文本时节省内存）。"""
        if not texts:
            return np.array([]).reshape(0, self.dim)

        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i: i + batch_size]
            all_embeddings.append(self.encode(batch))
        return np.vstack(all_embeddings)



# ---------- 单例工厂 ----------
_embedding_instances: dict[tuple[str, str], "EmbeddingModel"] = {}
_embedding_lock = threading.Lock()


def get_embedding_model(config) -> "EmbeddingModel":
    """EmbeddingModel 单例工厂。

    以 (model_name, device) 为 key 缓存，
    相同配置只加载一次，多处调用共享同一实例。
    """
    key = (config.embedding_model, config.embedding_device)
    with _embedding_lock:
        if key not in _embedding_instances:
            _embedding_instances[key] = EmbeddingModel(
                model_name=config.embedding_model,
                device=config.embedding_device,
            )
        return _embedding_instances[key]
