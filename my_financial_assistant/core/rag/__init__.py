
"""RAG 知识库模块 - 政策风向追踪

使用方式:
    1. MCP 工具方式（推荐）:
        from my_financial_assistant.rag import register_rag_tools
        mcp = FastMCP("MyServer")
        processor, retriever = create_rag_service()
        register_rag_tools(mcp, processor, retriever)

    2. 直接调用方式:
        from my_financial_assistant.rag import create_rag_service
        processor, retriever = create_rag_service()
        result = retriever.search("最新降准政策")
"""

from .config import RAGConfig
from .document_process_pipeline import DocumentProcessPipeline
from .retriever import HybridRetriever


__all__ = [
    "RAGConfig",
    "DocumentProcessorPipeline",
    "HybridRetriever",
]