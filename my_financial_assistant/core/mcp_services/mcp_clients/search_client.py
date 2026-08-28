from fastmcp import Client

"""
暂时单独用来给search服务用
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
        }


    }
}

def create_search_client():
    client = Client(config)
    return client

if __name__ == '__main__':
    create_search_client()
