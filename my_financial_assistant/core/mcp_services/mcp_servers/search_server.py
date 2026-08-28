# my_financial_assistant/mcp_servers/search_server.py
"""网络搜索 MCP Server - 基于 SerpAPI"""

import os, json, sys
from dotenv import load_dotenv
from fastmcp import FastMCP
from serpapi import SerpApiClient

load_dotenv()

mcp = FastMCP(
    "search-tools",
    instructions="网络搜索与信息检索工具集",
)


@mcp.tool
def web_search(query: str) -> str:
    """
    一个基于SerpApi的网页搜索引擎工具，当其他专用工具失效时，可以用作兜底工具获取需要的信息。
    ### 使用指引
    在查询的时候请尽量遵循用户的原意，不要自顾自的添加查询关键字。
    例如：[
    {"用户问题": “贵州茅台股价现在多少钱”,“对应query”:"贵州茅台 股价"},
    {"用户问题": “今天北京天气怎么样”,“对应query”:"今日 北京 天气"}]

    注意自己查询的数据是否具有时效性
    """
    print(f"[search]: 正在执行 [SerpApi] 网页搜索: {query}")
    try:
        api_key = os.getenv("SERPAPI_API_KEY")
        if not api_key:
            return "错误: SERPAPI_API_KEY 未在 .env 文件中配置。"

        params = {
            "engine": "google",
            "q": query,
            "api_key": api_key,
            "gl": "cn",
            "hl": "zh-cn",
        }

        client = SerpApiClient(params)
        results = client.get_dict()
        # 智能解析: 优先寻找最直接的答案
        ab = results.get("answer_box")
        if ab and isinstance(ab, dict):
            # 🎯 金融行情数据
            if ab.get("type") == "finance_results" and "price" in ab:
                stock = ab.get("stock", "")
                currency = ab.get("currency", "")
                price = ab["price"]
                movement = ab.get("price_movement", {})
                pct = movement.get("percentage", "")
                direction = movement.get("movement", "")
                market_date = ab.get("market", {}).get("date", "")

                lines = [f"{stock} 最新价: {price} {currency}"]
                if pct:
                    arrow = "↑" if direction == "Up" else "↓" if direction == "Down" else ""
                    lines.append(f"涨跌幅: {arrow}{pct}%")
                if market_date:
                    lines.append(f"行情时间: {market_date}")

                # 附加表格数据（开盘/最高/最低等）
                for item in ab.get("table", []):
                    lines.append(f"{item['name']}: {item['value']}")

                return "\n".join(lines)

            # 通用 answer_box
            answer = ab.get("answer") or ab.get("snippet") or ab.get("contents")
            if answer:
                return str(answer)

        elif ab and isinstance(ab, list) and ab:
            return "\n".join(str(item) for item in ab[:3])

        # knowledge_graph fallback
        kg = results.get("knowledge_graph", {})
        if kg.get("description"):
            return kg["description"]

        # organic_results fallback
        if results.get("organic_results"):
            snippets = [
                f"[{i+1}] {res.get('title', '')}\n{res.get('snippet', '')}"
                for i, res in enumerate(results["organic_results"][:3])
            ]
            return "\n\n".join(snippets)

        return f"对不起，没有找到关于 '{query}' 的信息。"

    except Exception as e:
        return f"搜索时发生错误: {e}"

if __name__ == "__main__":
    mcp.run()