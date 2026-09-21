from fastmcp import Client

"""
MCP 客户端统一入口：搜索、行情、本地知识库（RAG）都挂在这里。

注意：knowledge_helper（rag_server）启动时要预热 docling/embedding/reranker
模型，首次握手可能要 1~2 分钟，所以 Client 的 init_timeout 必须放宽。
"""

config = {
    "mcpServers": {
        "search_helper": {
            "command": "python",
            "args": ["./my_financial_assistant/core/mcp_services/mcp_servers/search_server.py"],
            "env": {"LOG_LEVEL": "INFO"}
        },
        "financial_data_helper": {
            "command": "python",
            "args": ["./my_financial_assistant/core/mcp_services/mcp_servers/financial_market_data_server.py"],
            "env": {"LOG_LEVEL": "INFO"}
        },
        "knowledge_helper": {
            "command": "python",
            "args": ["./my_financial_assistant/core/mcp_services/mcp_servers/rag_server.py"],
            "env": {"LOG_LEVEL": "INFO"}
        }


    }
}

def create_search_client():
    # init_timeout：等最慢的服务（rag_server 模型预热）完成初始化握手
    client = Client(config, init_timeout=180)
    return client

if __name__ == '__main__':
    create_search_client()
