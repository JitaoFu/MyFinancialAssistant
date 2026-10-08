# regression_market_data.py — 行情层手动回归脚本（非 pytest，直接函数调用）
# 跑法: python tools/regression_market_data.py（需要联网，腾讯/新浪行情接口）
from my_financial_assistant.core.mcp_services.mcp_servers.financial_market_data_server import(
    get_a_stock_quote, get_a_stock_history,
    get_hk_stock_quote, get_hk_stock_history,
    get_us_stock_quote, get_us_stock_history,
)

passed, failed = [], []

def check(name, fn, *must_have):
    """must_have 关键词全部在场才算过。含'查询失败'的返回视为失败，
    除非'查询失败'在 must_have 里（异常输入用例）。"""
    try:
        out = fn()
        missing = [k for k in must_have if k not in out]
        if missing:
            failed.append(f"{name}: 缺 {missing}\n  返回前150字: {out[:150]}")
        elif "查询失败" in out and "查询失败" not in must_have:
            failed.append(f"{name}: 返回了查询失败\n  {out[:150]}")
        else:
            passed.append(name)
    except Exception as e:
        failed.append(f"{name}: 抛异常 {type(e).__name__}: {e}")

# ========== A股 ==========
check("A股quote-茅台", lambda: get_a_stock_quote("600519"),
      "贵州茅台", "市盈率", "总市值")
check("A股quote-错代码999999", lambda: get_a_stock_quote("999999"),
      "查询失败")
check("A股历史-日K", lambda: get_a_stock_history("600519", 20),
      "日K线", "开", "收")
check("A股历史-800日K", lambda: get_a_stock_history("603629", 800),
      "800", "日K线")
check("A股历史-周K切换", lambda: get_a_stock_history("600519", 1000),
      "周K线")

# ========== 港股 ==========
check("港股quote-腾讯", lambda: get_hk_stock_quote("00700"),
      "腾讯控股", "市盈率(TTM)", "总市值", "52周")
check("港股quote-代码清洗0700.HK", lambda: get_hk_stock_quote("0700.HK"),
      "腾讯控股")
check("港股quote-代码清洗hk0700", lambda: get_hk_stock_quote("hk0700"),
      "腾讯控股")
check("港股quote-错代码", lambda: get_hk_stock_quote("ZZZZZ"),
      "查询失败")
check("港股历史-800日K", lambda: get_hk_stock_history("00700", 800),
      "800", "日K线")
check("港股历史-周K切换", lambda: get_hk_stock_history("00700", 1000),
      "周K线")

# ========== 美股 ==========
check("美股quote-苹果", lambda: get_us_stock_quote("AAPL"),
      "苹果", "市盈率", "总市值", "延时")
check("美股历史-日K", lambda: get_us_stock_history("AAPL", 20),
      "日K线", "开", "收")
check("美股历史-800日K", lambda: get_us_stock_history("NVDA", 800),
      "800", "日K线")
check("美股历史-750仍日K", lambda: get_us_stock_history("AAPL", 750),
      "日K线", "750")
check("美股历史-周K切换", lambda: get_us_stock_history("AAPL", 1000),
      "周K线")
check("美股历史-月K切换", lambda: get_us_stock_history("AAPL", 2000),
      "月K线")
check("美股历史-后缀匹配TSLA", lambda: get_us_stock_history("TSLA", 50),
      "日K线")

# ========== 汇总 ==========
total = len(passed) + len(failed)
print(f"\n{'='*44}\n通过 {len(passed)}/{total} 项\n{'='*44}")
for name in passed: print(f"  ✅ {name}")
for msg in failed:  print(f"  ❌ {msg}")

if failed:
    print("\n有失败项，先修再关线。")
else:
    print("\n全部通过，行情层关闭，PROGRESS.md 更新后进 RAG。")