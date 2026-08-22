# ============ Mock 工具函数，直接返回字符串 ============
def query_stock_price(code: str) -> str:
    return f"{code} 当前价格 1486.00 元，涨幅 +1.25%"

# ============ ReAct 循环中真实可用的 _execute_tool ============
