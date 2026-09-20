import asyncio
from fastmcp import Client

# 单 server 直接用路径，不需要 config dict
client = Client("./my_financial_assistant/core/mcp_services/mcp_servers/financial_market_data_server.py")


async def main():
    async with client:
        # 关键：看实际加载的是哪个文件
        # 查看实际加载的 server 信息
        t = client.transport
        print(f"Transport type: {type(t).__name__}")
        if hasattr(t, 'command'):
            print(f"Command: {t.command}")
        if hasattr(t, 'args'):
            print(f"Args: {t.args}")

        # 1. 先看有哪些工具
        tools = await client.list_tools()
        print("可用工具:")
        for t in tools:
            print(f"  - {t.name}: {t.description}")

        # 2. 调用搜索
        result = await client.call_tool("get_a_stock_realtime", {"symbol": "600519"})
        print("\n搜索结果:")
        print(result.data)


asyncio.run(main())