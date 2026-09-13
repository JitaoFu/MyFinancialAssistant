"""向量数据库 - 基于 Qdrant，支持向量检索 + 元数据过滤"""
import logging
from typing import List, Dict, Optional, Tuple
import threading
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)

logger = logging.getLogger(__name__)


class VectorStore:
    """Qdrant 向量数据库封装。"""

    def __init__(self, config):
        self.config = config

        if config.qdrant_url == ":memory:":
            self._client = QdrantClient(location=":memory:")
        else:
            self._client = QdrantClient(
                url=config.qdrant_url,
                api_key=getattr(config, "qdrant_api_key", None),
            )

        self.collection_name = config.collection_name
        self.vector_dim = config.vector_dim
        self._ensure_collection()

        logger.info(
            f"VectorStore 初始化完成: collection={self.collection_name}, "
            f"dim={self.vector_dim}, url={config.qdrant_url}"
        )

    def _ensure_collection(self):
        """确保集合存在，不存在则创建。"""
        try:
            collections = self._client.get_collections()
            names = [c.name for c in collections.collections]

            if self.collection_name not in names:
                self._client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.vector_dim,
                        distance=Distance.COSINE,
                    ),
                )
                logger.info(f"创建向量集合: {self.collection_name}")
            else:
                logger.info(f"向量集合已存在: {self.collection_name}")
        except Exception as e:
            logger.error(f"检查/创建集合失败: {e}")
            raise

    def upsert(self, points: List[PointStruct]):
        """批量写入或更新点。

        Args:
            points: PointStruct 列表，每个包含 id / vector / payload
        """
        if not points:
            return
        self._client.upsert(
            collection_name=self.collection_name,
            points=points,
        )
        logger.info(f"写入 {len(points)} 个向量点到 Qdrant")

    def search(
            self,
            query_vector: List[float],
            limit: int = 30,
            doc_type: Optional[str] = None,
            doc_id= None
    ) -> List[Dict]:
        """向量相似度搜索。"""

        must = []
        if doc_type:
            must.append(FieldCondition(key="doc_type", match=MatchValue(value=doc_type)))
        if doc_id:
            must.append(FieldCondition(key="doc_id", match=MatchValue(value=doc_id)))
        query_filter = Filter(must=must) if must else None

        result = self._client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            query_filter=query_filter,
            with_payload=True,
        )

        return [
            {
                "doc_id": p.payload.get("doc_id", ""),
                "chunk_id": p.payload.get("chunk_id", ""),
                "text": p.payload.get("text", ""),
                "title": p.payload.get("title", ""),
                "doc_type": p.payload.get("doc_type", ""),
                "section_path": p.payload.get("section_path", ""),
                "score": float(p.score),
            }
            for p in result.points
        ]

    def delete_by_doc_id(self, doc_id: str):
        """删除指定文档的所有向量点。"""
        self._client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="doc_id",
                        match=MatchValue(value=doc_id),
                    )
                ]
            ),
        )
        logger.info(f"从 Qdrant 删除文档: {doc_id}")

    def get_point_count(self) -> int:
        info = self._client.get_collection(self.collection_name)
        return info.points_count

    def count_by_doc_id(self, doc_id: str) -> int:
        """统计某 doc_id 的点数（供 exists/删除计数用）。"""
        result = self._client.count(
            collection_name=self.collection_name,
            count_filter=Filter(must=[
                FieldCondition(key="doc_id", match=MatchValue(value=doc_id))
            ]),
            exact=True,
        )
        return result.count

    def iter_payloads(self, page_size: int = 256):
        """滚动遍历全部 payload（供 list_all / 按文件名查找用）。"""
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self.collection_name,
                limit=page_size, offset=offset, with_payload=True,
            )
            if not points:
                break
            for p in points:
                yield p.payload
            if offset is None:
                break

# ---------- 单例工厂 ----------
_vector_store_instances: dict[tuple[str, str, int], "VectorStore"] = {}
_vector_store_lock = threading.Lock()


def get_vector_store(config) -> "VectorStore":
    """VectorStore 单例工厂。

    以 (url, collection, dim) 为 key 缓存。
    :memory: 模式下同参数返回同一个内存库，
    解决 processor 与 retriever 各自建库导致数据隔离的问题。
    """
    key = (config.qdrant_url, config.collection_name, config.vector_dim)
    with _vector_store_lock:
        if key not in _vector_store_instances:
            _vector_store_instances[key] = VectorStore(config)
        return _vector_store_instances[key]