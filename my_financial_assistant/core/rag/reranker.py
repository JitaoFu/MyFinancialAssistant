"""Reranker - 基于 BGE-Reranker 的交叉编码器重排序"""
import logging
import threading
from typing import List, Dict, Optional, Union

try:
    from FlagEmbedding import FlagReranker
    HAS_FLAG_EMBEDDING = True
except ImportError:
    HAS_FLAG_EMBEDDING = False

logger = logging.getLogger(__name__)


class Reranker:
    """BGE 交叉编码器重排序模型。"""

    def __init__(
            self,
            model_name: str = "BAAI/bge-reranker-v2-m3",
            device: str = "cpu",
    ):
        if not HAS_FLAG_EMBEDDING:
            raise ImportError(
                "请安装 FlagEmbedding: pip install FlagEmbedding"
            )

        logger.info(
            f"正在加载 Reranker 模型: {model_name} (device={device}) ..."
        )
        use_fp16 = device != "cpu"
        self._reranker = FlagReranker(
            model_name, use_fp16=use_fp16, devices=device
        )
        # HF tokenizers（Rust 实现）的 enable_truncation 不是线程安全的，
        # 并发 compute_score 会抛 "RuntimeError: Already borrowed"，加锁串行化
        self._lock = threading.Lock()
        self.model_name = model_name
        logger.info(f"Reranker 模型加载完成: {model_name}")

    def rerank(
            self,
            query: str,
            passages: List[str],
            top_k: int = 5,
            max_length: Optional[int] = None,
    ) -> List[Dict]:
        """对 passages 重排序，返回与 passages 等长且按分数降序的结果。

        返回: [{"passage": 原文, "score": 分数}, ...]，长度为
        min(len(passages), top_k)。passage 保留原文，调用方可凭
        引用/位置对应回自己携带 chunk_id 的候选对象。

        max_length: 交叉编码的最大 token 长度，None 用模型默认（512）。
        CPU 评测等算力受限场景可降到 256，耗时近似随长度平方下降；
        超长部分被截断，对"答案在块前半段"的场景影响很小。
        """
        if not passages:
            return []

        pairs = [[query, p] for p in passages]
        kwargs = {"max_length": max_length} if max_length else {}
        with self._lock:
            scores = self._reranker.compute_score(pairs, **kwargs)

        # compute_score 单条时返回标量，统一成列表
        if isinstance(scores, (int, float)):
            scores = [scores]
        scores = [float(s) for s in scores]

        if len(scores) != len(passages):
            raise RuntimeError(
                f"Reranker 输出数量({len(scores)})与输入数量({len(passages)})不一致，"
                f"分数无法按位置对齐"
            )

        # 按位置配对后降序排序——不再用 text 当 key，文本重复也不怕
        ranked = sorted(
            zip(range(len(passages)), scores),
            key=lambda x: x[1],
            reverse=True,
        )
        return [
            {"index": idx, "passage": passages[idx], "score": score}
            for idx, score in ranked[:top_k]
        ]
