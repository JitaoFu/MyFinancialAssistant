"""混合检索器 - BM25 + 向量检索 + RRF 融合 + BGE-Reranker 重排序"""
import logging
from collections import defaultdict
from typing import List, Dict, Optional
from .embedding import get_embedding_model
logger = logging.getLogger(__name__)


class HybridRetriever:
    """混合检索器：向量召回 → BM25 召回 → RRF 融合 → Reranker 精排"""

    def __init__(self, config=None):
        if config is None:
            from .config import RAGConfig
            config = RAGConfig()
        self.config = config

        from .vector_store import get_vector_store
        from .bm25_store import get_bm25_store
        from .reranker import Reranker

        self._embedding = get_embedding_model(self.config)
        self._vector_store = get_vector_store(self.config)
        self._bm25_store = get_bm25_store(index_path=config.bm25_index_path)
        self._reranker = Reranker(
            model_name=config.reranker_model,
            device=config.reranker_device,
        )
        logger.info("HybridRetriever 初始化完成")

    def search(
            self,
            query: str,
            top_k: int = 5,
            doc_type: Optional[str] = None,
            doc_id= None
    ) -> List[Dict]:
        """执行混合检索，返回精排后的结果列表。"""
        # 第1步: 向量检索
        query_vector = self._embedding.encode([query])[0].tolist()
        vector_results = self._vector_store.search(
            query_vector=query_vector,
            limit=self.config.search_top_k,
            doc_type=doc_type,
            doc_id=doc_id,
        )

        # 第2步: BM25 检索
        bm25_results = self._bm25_store.search(
            query,
            limit=self.config.search_top_k,
            doc_type=doc_type,
            doc_id=doc_id,
        )

        # 第3步: RRF 融合
        fused = self._rrf_fuse(vector_results, bm25_results)

        # 第4步: 以 chunk_id 去重，留余量给精排
        seen, rerank_candidates = set(), []
        for r in fused:
            if r["chunk_id"] in seen:
                continue
            seen.add(r["chunk_id"])
            rerank_candidates.append(r)
        rerank_candidates = rerank_candidates[: max(top_k * 4, 20)]

        if not rerank_candidates:
            return []

        # 第5步: BGE-Reranker 精排
        passages = [r["text"] for r in rerank_candidates]
        reranked = self._reranker.rerank(query, passages, top_k=top_k)

        # 第6步: 通过 index 回填分数到原候选（候选自带 chunk_id/doc_id，身份不丢）
        final_results = []
        for item in reranked:
            r = rerank_candidates[item["index"]]
            r["rerank_score"] = item["score"]
            final_results.append(r)

        final_results.sort(key=lambda x: x["rerank_score"], reverse=True)

        logger.info(
            f"检索完成: query={query[:30]}..., "
            f"向量召回={len(vector_results)}, "
            f"BM25召回={len(bm25_results)}, "
            f"最终返回={len(final_results)}"
        )
        return final_results[:top_k]

    def add_to_index(self, chunks):
        self._bm25_store.index(chunks)

    def delete_from_index(self, doc_id: str):
        self._bm25_store.delete_by_doc_id(doc_id)

    def delete_from_vector_store(self, doc_id: str):
        self._vector_store.delete_by_doc_id(doc_id)

    @staticmethod
    def _rrf_fuse(
            vector_results: List[Dict],
            bm25_results: List[Dict],
            k: float = 60.0,
    ) -> List[Dict]:
        """RRF 融合: score(doc) = Σ 1/(k + rank(doc))。

        前置条件: 两条召回路径的结果都携带 chunk_id。
        """
        rrf_scores = defaultdict(float)
        results_map = {}

        for rank, result in enumerate(vector_results, 1):
            key = result["chunk_id"]
            rrf_scores[key] += 1.0 / (k + rank)
            results_map.setdefault(key, result)

        for rank, result in enumerate(bm25_results, 1):
            key = result["chunk_id"]
            rrf_scores[key] += 1.0 / (k + rank)
            results_map.setdefault(key, result)

        fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        final = []
        for key, rrf_score in fused:
            result = results_map[key]
            result["rrf_score"] = rrf_score
            final.append(result)
        return final

