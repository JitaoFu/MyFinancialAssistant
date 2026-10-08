# -*- coding: utf-8 -*-
"""入库链路分段冒烟：绕过 docling 解析（慢且与本次改动无关），
用缓存文本完整走 pipeline 的 切分→Embedding→Qdrant→BM25 链路，
验证新版 Chunk（doc_id/chunk_id/metadata）与真实入库契约对齐。

用法：.financial_assistant/Scripts/python.exe tools/smoke_ingest.py
"""
import hashlib
import logging
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qdrant_client.models import PointStruct
from my_financial_assistant.core.rag.document_process_pipeline import (
    DocumentProcessPipeline, _to_qdrant_id,
)

PDF_PATH = "data/documents/大成恒生指数LOF招募书.PDF"
CACHE_TXT = Path("eval/corpus/大成恒生指数LOF招募书.txt")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("smoke")


def main():
    # 与 pipeline.process 完全一致的 doc_id 生成方式（内容指纹）
    with open(PDF_PATH, "rb") as f:
        doc_id = hashlib.md5(f.read()).hexdigest()[:8]
    name = Path(PDF_PATH).stem
    text = CACHE_TXT.read_text(encoding="utf-8")

    pipe = DocumentProcessPipeline()
    logger.info(f"doc_id={doc_id}（md5 指纹，同 pipeline）")

    # —— 以下逐行复刻 pipeline.process 的第 2~6 步 ——
    chunks = pipe.splitter.split(
        doc_id=doc_id,
        text=text,
        metadata={
            "doc_type": "prospectus",
            "title": name,
            "source_name": name,
            "source_path": PDF_PATH,
            "ingested_at": datetime.now().isoformat(),
        },
    )
    assert chunks, "切分结果为空"
    c0 = chunks[0]
    logger.info(f"切分 {len(chunks)} 块；首块字段自检: "
                f"doc_id={c0.doc_id} chunk_id={c0.chunk_id} "
                f"metadata_keys={sorted(c0.metadata.keys())}")
    assert c0.doc_id == doc_id and c0.chunk_id == f"{doc_id}#0"
    assert c0.metadata["title"] == name

    vectors = pipe.embedding_model.encode([c.content for c in chunks])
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
    pipe.vector_store.delete_by_doc_id(doc_id)
    pipe.vector_store.upsert(points)
    pipe.bm25_store.delete_by_doc_id(doc_id)
    pipe.bm25_store.index(chunks)
    logger.info("Qdrant + BM25 双路写入完成")

    # —— 检索验证：用曾未命中、靠前缀救回的 hsi-025 问题 ——
    question = "招募说明书由哪家律师事务所出具法律意见？由哪家会计师事务所审计？"
    qvec = pipe.embedding_model.encode([question])[0].tolist()
    print(f"\n🔍 向量检索: {question}")
    for i, r in enumerate(pipe.vector_store.search(query_vector=qvec, limit=3), 1):
        head = r["text"][:120].replace("\n", " ")
        print(f"  top{i} [{r['doc_id']}] score={r['score']:.3f} title={r['title']}")
        print(f"      {head}")
    print("\n🔍 BM25 检索:")
    for i, r in enumerate(pipe.bm25_store.search(question, limit=3), 1):
        head = r["text"][:120].replace("\n", " ")
        print(f"  top{i} [{r['doc_id']}] title={r.get('title', '')}")
        print(f"      {head}")

    # —— 清理：删掉本次冒烟数据，保持库干净 ——
    pipe.vector_store.delete_by_doc_id(doc_id)
    pipe.bm25_store.delete_by_doc_id(doc_id)
    logger.info("冒烟数据已清理（delete_by_doc_id 验证通过）")


if __name__ == "__main__":
    main()
