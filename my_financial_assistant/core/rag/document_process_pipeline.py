"""文档处理流水线：解析 → 切分 → Embedding → 入库"""
import logging
import uuid
import os
import hashlib
from typing import Optional

from qdrant_client.models import PointStruct

from .config import RAGConfig
from .parser import DocumentParser
from .splitter import TextSplitter
from .embedding import EmbeddingModel, get_embedding_model
from .vector_store import get_vector_store
from .bm25_store import BM25Store

logger = logging.getLogger(__name__)

# 用于从 chunk_id 生成稳定的 Qdrant 点 ID（UUID 格式）
_QDRANT_NS = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def _to_qdrant_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_QDRANT_NS, chunk_id))


class DocumentProcessPipeline:
    """端到端文档处理流水线。"""

    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or RAGConfig()
        self.parser = DocumentParser()
        self.splitter = TextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            min_chunk_size=self.config.min_chunk_size,
        )
        self.embedding_model = get_embedding_model(self.config)
        # 校验维度一致性，避免 Qdrant 建错维度
        if self.embedding_model.dim != self.config.vector_dim:
            logger.warning(
                f"vector_dim({self.config.vector_dim}) 与模型输出维度"
                f"({self.embedding_model.dim}) 不一致，已自动修正"
            )
            self.config.vector_dim = self.embedding_model.dim

        self.vector_store = get_vector_store(self.config)
        self.bm25_store = BM25Store(index_path=self.config.bm25_index_path)

        logger.info("DocumentProcessPipeline 初始化完成")

    def process(
            self,
            file_path: str,
            doc_type: str = "policy",
    ) -> dict:
        """处理单个文档：解析 → 切分 → Embedding → 写入向量库 + BM25 索引。"""
        # id = 内容指纹（内容不变 id 就不变，同内容不同名只存一份）
        name = os.path.splitext(os.path.basename(file_path))[0]
        with open(file_path, "rb") as f:
            doc_id = hashlib.md5(f.read()).hexdigest()[:8]

        logger.info(f"正在解析文档: {name} (type={doc_type}, id={doc_id})")
        try:
            # 1. 解析
            parsed_doc = self.parser.parse(
                file_path=file_path,
                doc_type=doc_type,
                doc_id=doc_id,
            )

            # 2. 切分
            chunks = self.splitter.split(
                doc_id=parsed_doc.doc_id,
                text=parsed_doc.content,
                metadata={
                    "doc_type": parsed_doc.doc_type,
                    "title": parsed_doc.title,              # 文档内标题，给人看的
                    "source_name": name,                    # 文件名，给删除/管理用的
                    "source_path": file_path,               # 原路径，排查问题用
                },
            )

            if not chunks:
                logger.warning(f"[{parsed_doc.doc_id}] 切分结果为空")
                return {
                    "doc_id": parsed_doc.doc_id,
                    "chunk_count": 0,
                    "title": parsed_doc.title,
                    "status": "warning_empty_chunks",
                }

            # 3. Embedding
            texts = [c.content for c in chunks]
            vectors = self.embedding_model.encode(texts)

            # 4. 写入向量库
            points = [
                PointStruct(
                    id=_to_qdrant_id(c.chunk_id),
                    vector=vec.tolist(),
                    payload={
                        "doc_id": c.doc_id,
                        "chunk_id": c.chunk_id,
                        "text": c.content,
                        **c.metadata,
                    },
                )
                for c, vec in zip(chunks, vectors)
            ]
            # 5. 删重复文档，然后重新入库
            self.vector_store.delete_by_doc_id(parsed_doc.doc_id)
            self.vector_store.upsert(points)

            # 6. 删重复索引，然后更新 BM25 索引
            self.bm25_store.delete_by_doc_id(parsed_doc.doc_id)
            self.bm25_store.index(chunks)

            logger.info(
                f"文档处理完成: {parsed_doc.doc_id}, {len(chunks)} 块已入库"
            )
            return {
                "doc_id": parsed_doc.doc_id,
                "chunk_count": len(chunks),
                "title": parsed_doc.title,
                "status": "success",
            }

        except Exception as e:
            logger.exception(f"文档处理失败: {file_path}")
            return {
                "doc_id": doc_id or "unknown",
                "chunk_count": 0,
                "title": "",
                "status": f"error: {str(e)}",
            }

    def delete_document(self, doc_id: str):
        """删除指定文档（向量库 + BM25）。"""
        self.vector_store.delete_by_doc_id(doc_id)
        self.bm25_store.delete_by_doc_id(doc_id)
        logger.info(f"文档已删除: {doc_id}")
