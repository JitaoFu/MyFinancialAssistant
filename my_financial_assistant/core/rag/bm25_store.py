"""BM25 倒排索引 - 基于 rank-bm25 + jieba 中文分词"""
import logging
import os
import pickle
import threading
from typing import List, Dict, Optional

try:
    import jieba
    HAS_JIEBA = True
except ImportError:
    HAS_JIEBA = False

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> List[str]:
    """中文分词。"""
    if HAS_JIEBA:
        return [t for t in jieba.cut(text) if t.strip()]
    return list(text)


class BM25Store:
    """BM25 倒排索引封装。

    支持：
    - 批量建索引
    - 关键词检索
    - 按 doc_id 软删除
    - 可选 pickle 持久化（bm25_index_path）
    """

    def __init__(self, index_path: Optional[str] = None):
        self._documents: List[Dict] = []
        self._tokenized: List[List[str]] = []
        self._bm25: Optional[BM25Okapi] = None
        self._deleted_doc_ids: set = set()
        self.index_path = index_path

        if index_path and os.path.exists(index_path):
            self._load()

        logger.info("BM25Store 初始化完成")

    # ------------------------------------------------------------------
    # 索引
    # ------------------------------------------------------------------
    def index(self, chunks):
        """记新账（纯追加，不清旧账——清账由 pipeline 显式调用 delete_by_doc_id）。"""
        changed = False
        for chunk in chunks:
            tokens = _tokenize(chunk.content)
            self._documents.append({
                "doc_id": chunk.doc_id,
                "chunk_id": chunk.chunk_id,
                "text": chunk.content,
                "metadata": dict(chunk.metadata),
            })
            self._tokenized.append(tokens)
            changed = True

        if changed:
            self._rebuild()
        self._save()
        logger.info(f"BM25 索引更新完成: 共 {len(self._documents)} 个文档块")


    def add_documents(self, doc_ids: List[str], texts: List[str], metadatas: Optional[List[Dict]] = None):
        """兼容接口：直接按 (doc_id, text) 添加。"""
        metadatas = metadatas or [{} for _ in doc_ids]
        chunks = []
        for doc_id, text, meta in zip(doc_ids, texts, metadatas):
            chunks.append(
                type("Chunk", (), {
                    "doc_id": doc_id,
                    "chunk_id": doc_id,
                    "content": text,
                    "metadata": meta,
                })()
            )
        self.index(chunks)

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    def search(
            self,
            query: str,
            limit: int = 30,
            doc_type: Optional[str] = None,
            doc_id= None
    ) -> List[Dict]:
        """BM25 关键词检索。"""
        if not self._bm25:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)

        ranked = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )

        results = []
        for idx, score in ranked:
            if score <= 0:
                break
            doc = self._documents[idx]
            # 跳过已软删除的文档
            if doc["doc_id"] in self._deleted_doc_ids:
                continue
            # doc_type 过滤（metadata 中存有 doc_type 时生效）
            if doc_type and doc["metadata"].get("doc_type") != doc_type:
                continue
            if doc_id and doc["doc_id"] != doc_id:      # ← 新增这一行
                continue
            results.append(
                {
                    "doc_id": doc["doc_id"],
                    "chunk_id": doc["chunk_id"],
                    "text": doc["text"],
                    "title": doc["metadata"].get("title", ""),
                    "doc_type": doc["metadata"].get("doc_type", ""),
                    "metadata": doc["metadata"],
                    "score": float(score),
                }
            )
            if len(results) >= limit:
                break
        return results

    # ------------------------------------------------------------------
    # 删除
    # ------------------------------------------------------------------
    def delete_by_doc_id(self, doc_id: str) -> int:
        """删除某个文档的所有账目，返回删掉的条数。"""
        before = len(self._documents)
        kept_docs, kept_tokens = [], []
        for doc, tokens in zip(self._documents, self._tokenized):
            if doc["doc_id"] == doc_id:
                continue          # 这份文档的账，划掉
            kept_docs.append(doc)
            kept_tokens.append(tokens)
        removed = before - len(kept_docs)

        if removed:
            self._documents = kept_docs
            self._tokenized = kept_tokens
            self._rebuild()
            self._save()
            logger.info(f"BM25 划掉旧账: doc_id={doc_id}, {removed} 条")
        return removed

    def clear_deleted(self):
        """硬清理已标记删除的文档，释放内存。"""
        original_count = len(self._documents)
        kept_docs, kept_tokens = [], []
        for doc, tokens in zip(self._documents, self._tokenized):
            if doc["doc_id"] not in self._deleted_doc_ids:
                kept_docs.append(doc)
                kept_tokens.append(tokens)
        self._documents = kept_docs
        self._tokenized = kept_tokens
        self._deleted_doc_ids.clear()
        self._rebuild()
        self._save()
        logger.info(
            f"BM25 清理完成: {original_count} -> {len(self._documents)} 个文档"
        )

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _rebuild(self):
        if self._tokenized:
            self._bm25 = BM25Okapi(self._tokenized)
        else:
            self._bm25 = None

    def _save(self):
        if not self.index_path:
            return
        try:
            os.makedirs(os.path.dirname(self.index_path) or ".", exist_ok=True)
            with open(self.index_path, "wb") as f:
                pickle.dump(
                    {
                        "documents": self._documents,
                        "tokenized": self._tokenized,
                        "deleted": self._deleted_doc_ids,
                    },
                    f,
                )
        except Exception as e:
            logger.warning(f"BM25 索引持久化失败: {e}")

    def _load(self):
        try:
            with open(self.index_path, "rb") as f:
                data = pickle.load(f)
            self._documents = data.get("documents", [])
            self._tokenized = data.get("tokenized", [])
            self._deleted_doc_ids = data.get("deleted", set())
            self._rebuild()
            logger.info(f"BM25 索引已加载: {len(self._documents)} 个文档块")
        except Exception as e:
            logger.warning(f"BM25 索引加载失败，将重建空索引: {e}")

    # ---------- 单例工厂 ----------
_bm25_instances: dict[str, "BM25Store"] = {}
_bm25_lock = threading.Lock()

_MEMORY_KEY = ":memory:"


def get_bm25_store(index_path: Optional[str] = None) -> "BM25Store":
    """BM25Store 单例工厂。

    以 index_path 为 key 缓存。同一进程内无论谁调用
    （processor 入库、retriever 检索、MCP server 管理），
    拿到的都是同一个实例——根治"双实例索引不同步"问题。

    注意: index_path=None 表示纯内存模式，所有 None 调用方
    共享同一个内存实例（key 统一为 ":memory:"）。
    """
    key = index_path or _MEMORY_KEY
    with _bm25_lock:
        if key not in _bm25_instances:
            _bm25_instances[key] = BM25Store(index_path=index_path)
        return _bm25_instances[key]
