import os
import sys
from pathlib import Path

from fastmcp import Client

"""
MCP 客户端统一入口：搜索、行情、本地知识库（RAG）都挂在这里。

注意：knowledge_helper（rag_server）启动时要预热 docling/embedding/reranker
模型，首次握手可能要 1~2 分钟，所以 Client 的 init_timeout 必须放宽。

健壮性（2026-09-22 修复）：
- server 脚本用绝对路径（以此文件位置推导项目根），不再依赖"从项目根目录启动"
  ——之前从 demo/ 目录启动 Chainlit 时相对路径解析失败、MCP 全部连不上
- command 用 sys.executable（当前解释器），不再依赖 PATH 里的 python 指向 venv
"""

_SERVERS_DIR = (
    Path(__file__).resolve().parent.parent / "mcp_servers"  # .../core/mcp_services/mcp_servers
)


def _server(script: str) -> dict:
    return {
        "command": sys.executable,
        "args": [str(_SERVERS_DIR / script)],
        # MCP stdio 默认只给子进程一份极简环境（没有 PYTHONPATH/QDRANT_URL 等）。
        # 这里继承父进程环境：容器里靠 PYTHONPATH 找项目包、靠 QDRANT_URL 找向量库；
        # 本机 venv 下这些变量不存在也不影响（包已 pip 安装、配置走默认值）。
        "env": {**os.environ, "LOG_LEVEL": "INFO"},
    }


config = {
    "mcpServers": {
        "search_helper": _server("search_server.py"),
        "financial_data_helper": _server("financial_market_data_server.py"),
        "knowledge_helper": _server("rag_server.py"),
    }
}


def create_search_client():
    # init_timeout：等最慢的服务（rag_server 模型预热）完成初始化握手
    client = Client(config, init_timeout=180)
    return client


if __name__ == '__main__':
    create_search_client()
