# my_financial_assistant/mcp_servers/rag_server.py
"""本地知识库 MCP Server - 暴露 RAG 知识库的增删查能力

工具集:
    upload_document    上传文档（含覆盖语义），异步解析，立即返回
    get_ingest_status  查询某个文档的入库状态（解析中/就绪/失败）
    list_documents     列出知识库中所有文档及其状态
    delete_document    删除文档及其全部 chunks
    search             语义检索知识库，返回带来源的相关片段

架构说明（重要）:
    本进程独立持有 RAG 管线（解析模型、向量库、检索器），
    主助手程序通过 MCP 客户端连接本 server 使用这些工具。
    因此模型加载发生在本进程启动时，请通过 stdio 由客户端拉起，
    而不是手动双击运行。

状态存于内存（ingest_status），进程重启即失效——这是刻意的设计：
    持久化的入库记录以向量库/BM25 索引为准，list_documents
    直接从存储层读取，不依赖这份内存表。
"""
import logging
from pathlib import Path as _Path

# 日志写到项目根目录（由此文件位置推导，兼容 Windows 和 Linux 容器）
_PROJECT_ROOT = _Path(__file__).resolve().parents[4]
logging.basicConfig(
    filename=str(_PROJECT_ROOT / "rag_server.log"),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    force=True,
)

import faulthandler
_f = open(_PROJECT_ROOT / "rag_stack.log", "w")
faulthandler.dump_traceback_later(20, repeat=True, file=_f)

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import sys
import time
import uuid
import logging
import threading
import hashlib
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Dict, List, Optional

from dotenv import load_dotenv
from fastmcp import FastMCP



load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("rag-server")

mcp = FastMCP(
    "knowledge-tools",
    instructions=(
        "本地知识库（个人税务/财务文档）检索与管理工具集。"
        "查询税务优惠政策、调研报告等本地文档内容时优先使用 search；"
        "需要更新知识库时使用 upload_document / delete_document。"
    ),
)

# ============================================================
# RAG 后端适配层
# ------------------------------------------------------------
# 这里把项目现有的管线接到统一接口上。按你 document_process_pipeline
# 的实际类名/方法名改这三个方法即可，其余代码不用动。
# ============================================================

def _content_doc_id(path: str) -> str:
    """与 pipeline.process 相同的内容指纹算法，用于上传时提前算 doc_id。"""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:8]


class RAGBackend:
    """对接现有管线的适配层（pipeline + retriever 同进程共享）。"""

    def __init__(self):

        from my_financial_assistant.core.rag.document_process_pipeline import (
            DocumentProcessPipeline,
        )
        from my_financial_assistant.core.rag.retriever import HybridRetriever

        self.pipeline = DocumentProcessPipeline()
        self.retriever = HybridRetriever(self.pipeline.config)

        # 关键：共享 BM25 实例，否则入库后检索端看不到新文档
        self.retriever._bm25_store = self.pipeline.bm25_store

        # 复用单例引用（等价于 get_vector_store 的缓存实例）
        self.vector_store = self.pipeline.vector_store
        logger.info("RAGBackend 初始化完成（pipeline + retriever 共享索引）")

    # ---------------- 入库 ----------------

    def ingest(self, file_path: str, doc_type: str, doc_id: str) -> Dict:
        """阻塞执行解析入库。返回 {status, chunks, error}。"""
        result = self.pipeline.process(file_path, doc_type=doc_type)
        status = result.get("status", "")

        if status == "success":
            self._cleanup_old_versions(result["doc_id"], os.path.basename(file_path))
            return {"status": "success", "chunks": result["chunk_count"], "error": None}

        # warning_empty_chunks / error: ... 都按失败处理
        return {"status": "failed", "chunks": 0, "error": status or "未知错误"}

    def _cleanup_old_versions(self, new_doc_id: str, filename: str):
        """同名不同内容 → 内容hash不同 → 删掉同名旧版本（覆盖语义）。"""
        groups: Dict[str, set] = defaultdict(set)   # source_name -> {doc_id}
        for payload in self.vector_store.iter_payloads():
            src = payload.get("source_name", "")
            if src:
                groups[src].add(payload.get("doc_id", ""))
        stale = groups.get(filename, set()) - {new_doc_id}
        for old_id in stale:
            logger.info(f"覆盖更新: 删除同名旧版本 {old_id} ({filename})")
            self.pipeline.delete_document(old_id)

    # ---------------- 删除/存在/列表 ----------------

    def delete(self, doc_id: str) -> int:
        removed = self.vector_store.count_by_doc_id(doc_id)
        self.pipeline.delete_document(doc_id)
        return removed

    def exists(self, doc_id: str) -> bool:
        return self.vector_store.count_by_doc_id(doc_id) > 0

    def list_all(self) -> List[Dict]:
        """按 doc_id 聚合 Qdrant 元数据。"""
        groups: Dict[str, Dict] = {}
        for payload in self.vector_store.iter_payloads():
            did = payload.get("doc_id", "")
            if not did:
                continue
            g = groups.setdefault(did, {
                "doc_id": did,
                "title": payload.get("title", "") or payload.get("source_name", ""),
                "source_name": payload.get("source_name", ""),
                "doc_type": payload.get("doc_type", ""),
                "chunk_count": 0,
                "ingested_at": payload.get("ingested_at", "?"),
            })
            g["chunk_count"] += 1
        return list(groups.values())

    # ---------------- 检索 ----------------

    def search(self, query: str, top_k: int, doc_id: Optional[str]) -> List[Dict]:
        results = self.retriever.search(query, top_k=top_k, doc_id=doc_id)
        return [
            {
                "doc_id": r.get("doc_id", ""),
                "title": r.get("title", ""),
                "text": r.get("text", ""),
                "score": r.get("rerank_score", r.get("score")),
            }
            for r in results
        ]


# ============================================================
# 后台入库管理
# ============================================================

_backend: Optional[RAGBackend] = None
_backend_lock = threading.Lock()

# 入库状态表（内存）: doc_id -> {"status", "error", "chunks", "updated_at"}
ingest_status: Dict[str, Dict] = {}

# 解析是重活（Docling 加载模型跑推理），限制并发=1 串行处理，
# 避免两份大 PDF 同时解析把内存打爆（你这台机器有前科）
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")


def get_backend() -> RAGBackend:
    global _backend
    if _backend is None:
        with _backend_lock:
            if _backend is None:      # 双重检查，只初始化一次
                _backend = RAGBackend()
    return _backend


def _doc_id_error(doc_id: str) -> str:
    return f"文档 '{doc_id}' 不存在或尚未入库，可先用 list_documents 查看。"


def _do_ingest(doc_id: str, file_path: str, doc_type: str) -> None:
    """后台线程入口：解析入库，并更新状态表。"""
    started = time.time()
    try:
        result = get_backend().ingest(file_path, doc_type, doc_id)
        if result["status"] == "success":
            ingest_status[doc_id] = {
                "status": "ready",
                "error": None,
                "chunks": result.get("chunks", 0),
                "updated_at": datetime.now().isoformat(),
            }
            logger.info(f"[ingest] {doc_id} 入库成功, "
                        f"chunks={result.get('chunks', 0)}, "
                        f"耗时 {time.time() - started:.1f}s")
        else:
            ingest_status[doc_id] = {
                "status": "failed",
                "error": result.get("error", "未知错误"),
                "chunks": 0,
                "updated_at": datetime.now().isoformat(),
            }
            logger.error(f"[ingest] {doc_id} 入库失败: {result.get('error')}")
    except Exception as e:
        ingest_status[doc_id] = {
            "status": "failed",
            "error": f"{type(e).__name__}: {e}",
            "chunks": 0,
            "updated_at": datetime.now().isoformat(),
        }
        logger.exception(f"[ingest] {doc_id} 入库异常")


# ============================================================
# MCP 工具定义
# ============================================================

@mcp.tool
def upload_document(
        file_path: str,
        doc_type: str = "policy",
        doc_id: Optional[str] = None,
) -> str:
    """上传本地文档到知识库（支持 PDF/Word/HTML）。异步解析，立即返回。

    ### 使用指引
    - 同名文件重新上传视为覆盖更新（旧版本在新版本解析成功后自动清除）。
    - 上传后用 get_ingest_status 确认解析完成，再检索。
    """
    path = os.path.abspath(file_path)
    if not os.path.exists(path):
        return f"错误: 文件不存在: {path}"

    doc_id = _content_doc_id(path)          # 提前算好，返回给调用方
    backend = get_backend()
    overwrite = backend.exists(doc_id) or any(
        d["source_name"] == os.path.basename(path) for d in backend.list_all()
    )

    ingest_status[doc_id] = {"status": "parsing", "error": None,
                             "chunks": 0, "updated_at": datetime.now().isoformat()}
    _executor.submit(_do_ingest, doc_id, path, doc_type)

    prefix = "已受理覆盖更新" if overwrite else "已受理新增"
    return (
        f"{prefix}: doc_id={doc_id}\n"
        f"文档正在后台解析（大 PDF 可能需要数十秒），"
        f"请稍后用 get_ingest_status(doc_id=\"{doc_id}\") 查询进度。"
    )


@mcp.tool
def get_ingest_status(doc_id: str) -> str:
    """查询文档入库状态。

    返回 parsing（解析中）/ ready（可检索）/ failed（失败，含原因）/ unknown。
    """
    info = ingest_status.get(doc_id)
    if info is None:
        # 内存表没有记录，但存储层有 → 大概率是进程重启前的旧文档
        if get_backend().exists(doc_id):
            return f"doc_id={doc_id}: ready（历史入库文档，重启前的记录）"
        return _doc_id_error(doc_id)

    status = info["status"]
    if status == "parsing":
        return (f"doc_id={doc_id}: 解析中（自 "
                f"{info['updated_at']} 起），请稍后再查询。")
    if status == "ready":
        return (f"doc_id={doc_id}: ready，"
                f"共 {info['chunks']} 个 chunks，可进行检索。")
    # failed
    return (f"doc_id={doc_id}: 解析失败。\n原因: {info['error']}\n"
            f"请检查文件是否为有效 PDF/Word，或查看服务端日志。")


@mcp.tool
def list_documents() -> str:
    """列出知识库中所有已入库文档（doc_id、标题、文件名、chunk 数、入库时间）。

    文件名（source_name）随标题一起返回：文档内标题可能是管理人名等
    区分度不高的文本（同管理人有多份文档时会撞名），文件名通常能区分。
    """
    docs = get_backend().list_all()
    if not docs:
        return "知识库为空，可先用 upload_document 上传文档。"

    lines = [f"共 {len(docs)} 份文档:"]
    for d in docs:
        title = d.get("title") or "(无标题)"
        src = d.get("source_name", "")
        src_note = f"（文件: {src}）" if src and src != title else ""
        lines.append(
            f"- [{d['doc_id']}] {title}{src_note} | "
            f"{d.get('chunk_count', '?')} chunks | "
            f"入库于 {d.get('ingested_at', '?')}"
        )
    return "\n".join(lines)


@mcp.tool
def delete_document(doc_id: str) -> str:
    """从知识库中删除指定文档及其全部检索片段（不可恢复）。"""
    logger.info(f"收到删除请求 doc_id={doc_id}")
    backend = get_backend()
    if not backend.exists(doc_id):
        return _doc_id_error(doc_id)

    try:
        removed = backend.delete(doc_id)
        ingest_status.pop(doc_id, None)
        return f"已删除 doc_id={doc_id}，共移除 {removed} 个 chunks。"
    except Exception as e:
        logger.exception(f"[rag] 删除失败 doc_id={doc_id}")
        return f"删除时发生错误: {e}"


@mcp.tool
def search(query: str, top_k: int = 5, doc_id: Optional[str] = None) -> str:
    """在本地知识库中检索与 query 最相关的文档片段。

    ### 使用指引
    - 返回片段按相关性排序，包含来源文档与所在章节，引用时请注明来源。
    - doc_id 参数可限定只在某份文档内检索（需先 list_documents 获取）。
    - 若返回"没有找到"，可以尝试换一种更具体的问法，或用 web_search 兜底。
    """

    logger.info(f"检索 query={query!r}, top_k={top_k}, doc_id={doc_id}")
    top_k = max(1, min(int(top_k), 20))  # 限制范围，防止滥用

    backend = get_backend()
    if doc_id and not backend.exists(doc_id):
        return _doc_id_error(doc_id)

    try:
        results = backend.search(query, top_k=top_k, doc_id=doc_id)
    except Exception as e:
        logger.exception("[rag] 检索异常")
        return f"检索时发生错误: {e}"

    if not results:
        scope = f"文档 {doc_id}" if doc_id else "知识库"
        return f"在{scope}中没有找到与 '{query}' 相关的内容。"

    lines = [f"共找到 {len(results)} 条相关片段:\n"]
    for i, r in enumerate(results, 1):
        source = r.get("title") or r.get("doc_id", "?")
        score = r.get("score")
        score_str = f" (相关度 {score:.3f})" if isinstance(score, float) else ""
        lines.append(
            f"[{i}] 来源: {source}{score_str}\n"
            f"{r.get('text', '').strip()}\n"
        )
    return "\n".join(lines)



# ============================================================
# 入口
# ============================================================

if __name__ == "__main__":
    try:
        get_backend()                    # ← 主线程自己跑，跑完才往下
        logger.info("RAG 后端就绪（预热完成）")
    except Exception:
        logger.exception("RAG 后端初始化失败，进程退出")
        os._exit(1)

    mcp.run()                            # ← 只有预热结束后才会执行


