# mcp_servers/rag_server.py
from mcp.server.fastmcp import FastMCP

from core.rag.document_process_pipeline import DocumentProcessPipeline
from core.rag.retriever import HybridRetriever

mcp = FastMCP("rag-tools",
              instructions="This server contains common RAG tools")

# 全局单例，避免每次工具调用都重新初始化
processor = DocumentProcessPipeline()
retriever = HybridRetriever()


@mcp.tool()
def add_document(file_path: str, doc_type: str = "policy") -> str:
    """将政策文件、会议报告或公众号文章上传到知识库进行持久化，以供后续使用

    支持 PDF、Word、HTML、TXT 格式。
    """
    try:
        result = processor.process(file_path=file_path, doc_type=doc_type)
        if result["status"] != "success":
            return f"文档入库失败：{result['status']}"
        return (
            f"文档入库成功：{result['doc_id']}（标题：{result['title']}），"
            f"共切分为 {result['chunk_count']} 个片段并已索引。"
        )
    except Exception as e:
        return f"文档入库失败：{str(e)}"


@mcp.tool()
def search_knowledge(query: str, top_k: int = 5) -> str:
    """在本地财务知识库中搜索政策条款、会议决议或行业分析。"""
    try:
        results = retriever.search(query=query, top_k=top_k)
        if not results:
            return "未在知识库中找到相关信息。"

        formatted = []
        for i, doc in enumerate(results, 1):
            score = doc.get("rerank_score", doc.get("rrf_score", 0.0))
            formatted.append(
                f"【片段 {i}】（来源：{doc.get('title', doc.get('doc_id', ''))}，"
                f"相关度：{score:.2f}）\n{doc['text']}"
            )
        return "\n\n".join(formatted)
    except Exception as e:
        return f"检索失败：{str(e)}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
