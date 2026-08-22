# tools.py

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "query_stock_price",
            "description": "根据股票代码查询实时股价",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "股票代码，如 600519"
                    }
                },
                "required": ["code"]
            }
        }
    }
]

