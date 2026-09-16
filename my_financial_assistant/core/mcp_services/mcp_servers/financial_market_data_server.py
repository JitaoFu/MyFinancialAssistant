from fastmcp import FastMCP
import os
import requests
import pandas as pd
import akshare as ak
import ta
from datetime import datetime

mcp = FastMCP("FinanceDataServer",
              instructions="存放用于查询金融市场数据的工具，可查询股市，债市，贵金属数据等等，目前不支持除A股，港股，美股之外的股市")


# ============================================================
# 一、A股行情
# ============================================================

import requests

@mcp.tool()
def get_a_stock_quote(symbol: str) -> str:
    """获取A股个股实时行情。
    symbol: 股票代码，如 600519、000001
    """
    try:
        # 腾讯接口前缀：sh=沪市, sz=深市
        if symbol.startswith(("6", "9")):
            code = f"sh{symbol}"
        else:
            code = f"sz{symbol}"

        url = f"http://qt.gtimg.cn/q={code}"
        resp = requests.get(url, timeout=10)
        resp.encoding = "gbk"
        text = resp.text.strip()

        # 返回格式: v_sh600519="1~贵州茅台~600519~1304.66~...";
        if '="' not in text or text.endswith('="";'):
            return f"查询失败: 未找到股票 {symbol}"

        raw = text.split('"')[1]
        fields = raw.split("~")
        if len(fields) < 45:
            return f"查询失败: 数据解析异常 {symbol}"

        name       = fields[1]
        price      = float(fields[3])
        change_pct = float(fields[32])
        change_amt = float(fields[31])
        open_p     = float(fields[5])
        high       = float(fields[33])
        low        = float(fields[34])
        volume     = int(float(fields[6]))   # 手
        amount     = float(fields[37])       # 万元
        turnover   = float(fields[38])
        pe         = float(fields[39])
        total_mv   = float(fields[45]) if len(fields) > 45 else 0  # 亿
        circ_mv    = float(fields[44]) if len(fields) > 44 else 0  # 亿

        return (
            f"📈 {name} ({symbol})\n"
            f"最新价: {price}\n"
            f"涨跌幅: {change_pct}% | 涨跌额: {change_amt}\n"
            f"今开: {open_p} | 最高: {high} | 最低: {low}\n"
            f"成交量: {volume}手 | 成交额: {amount:.0f}万\n"
            f"换手率: {turnover}% | 市盈率(动态): {pe}\n"
            f"总市值: {total_mv:.2f}亿 | 流通市值: {circ_mv:.2f}亿"
        )
    except Exception as e:
        return f"查询失败: {e}"


@mcp.tool()
def get_a_stock_history(symbol: str, days: int = 20) -> str:
    """获取A股个股历史行情（前复权）。symbol 为6位代码如 600519、000001、
    300750。days 为交易日数量：≤800 返回日K线（约3年），≤1500 返回周K线，
    更大返回月K线。数据截至最近一个交易日。"""
    try:
        s = symbol.strip().zfill(6)
        prefix = "sh" if s.startswith(("6", "9", "5")) else "sz"
        return _history_tool(f"{prefix}{s}", days, s)
    except Exception as e:
        return f"查询失败: {e}"


@mcp.tool()
def get_a_stock_index() -> str:
    """获取A股主要指数实时行情（上证、深证、创业板、科创50等）"""
    try:
        # 使用 s_ 前缀简化接口，字段更稳定
        index_codes = {
            "s_sh000001": "上证指数",
            "s_sz399001": "深证成指",
            "s_sz399006": "创业板指",
            "s_sh000688": "科创50",
            "s_sh000300": "沪深300",
            "s_sh000016": "上证50",
            "s_sz399905": "中证500",
        }
        codes_str = ",".join(index_codes.keys())
        url = f"http://qt.gtimg.cn/q={codes_str}"
        resp = requests.get(url, timeout=10)
        resp.encoding = "gbk"
        text = resp.text.strip()

        lines = ["📈 A股主要指数实时行情"]
        lines.append(f"{'指数名称':<10} {'最新价':>10} {'涨跌额':>10} {'涨跌幅':>8} {'成交额(亿)':>12}")
        lines.append("-" * 56)

        for line in text.split(";"):
            line = line.strip()
            if not line or '="' not in line:
                continue
            raw = line.split('="')[1].rstrip('"')
            fields = raw.split("~")
            # s_ 前缀格式: 0=市场, 1=名称, 2=代码, 3=现价, 4=涨跌额, 5=涨跌幅%, 6=成交量(手), 7=成交额(万)
            if len(fields) < 8:
                continue
            name = fields[1]
            price = float(fields[3]) if fields[3] else 0
            change = float(fields[4]) if fields[4] else 0
            pct = float(fields[5]) if fields[5] else 0
            amount = float(fields[7]) / 10000 if fields[7] else 0  # 万元→亿元
            sign = "+" if change >= 0 else ""
            lines.append(f"{name:<10} {price:>10.2f} {sign}{change:>9.2f} {sign}{pct:>7.2f}% {amount:>12.2f}")

        return "\n".join(lines)
    except Exception as e:
        return f"查询失败: {e}"

@mcp.tool()
def get_hk_stock_quote(symbol: str) -> str:
    """获取港股个股实时行情（含市盈率、市值）。symbol 为5位数字代码，
    如 00700、09988（'0700.HK' 应转为 '00700'）。"""
    try:
        # 抽数字兼容各种格式: 0700.HK / hk0700 / 700 / 00700
        s = "".join(ch for ch in symbol if ch.isdigit())
        if len(s) > 5:
            s = s[-5:]          # 防止 "HK00700" 之类前缀混入多余数字
        s = s.zfill(5)
        if len(s) != 5 or s == "00000":
            return f"查询失败: 无法识别港股代码 {symbol}"
        p = _gtimg_raw(f"hk{s}")
        if not p or p[3] in ("", "0"):
            return f"查询失败: 未找到港股 {s}"
        cap = float(p[45])
        cap_str = (f"{cap/10000:.2f}万亿港元" if cap >= 10000
                   else f"{cap:.1f}亿港元")
        return (f"{p[1]}({s}.HK) 现价 {p[3]} {p[75]}，"
                f"涨跌 {p[31]}({p[32]}%)，今高 {p[33]} 今低 {p[34]}，"
                f"市盈率(TTM) {p[39]}，总市值 {cap_str}，"
                f"52周区间 {p[49]}~{p[48]}，"
                f"行情时间 {p[30]}（腾讯行情接口）")
    except Exception as e:
        return f"查询失败: {e}"


@mcp.tool()
def get_hk_stock_history(symbol: str, days: int = 20) -> str:
    """获取港股个股历史行情（前复权）。symbol 为5位数字代码如 00700、09988
    （'0700.HK' 应转为 '00700'）。days 为交易日数量：≤800 返回日K线（约3年），
    ≤1500 返回周K线，更大返回月K线。数据截至最近一个交易日。"""
    try:
        s = "".join(ch for ch in symbol if ch.isdigit())
        if len(s) > 5:
            s = s[-5:]
        s = s.zfill(5)
        if len(s) != 5 or s == "00000":
            return f"查询失败: 无法识别港股代码 {symbol}"
        return _history_tool(f"hk{s}", days, f"hk{s}")
    except Exception as e:
        return f"查询失败: {e}"

@mcp.tool()
def get_us_stock_quote(symbol: str) -> str:
    """获取美股个股实时行情（含市盈率、市值）。symbol 为美股代码，
    如 AAPL, TSLA, NVDA, MSFT, GOOGL，无需交易所后缀。
    注意：数据延时约15分钟。"""
    try:
        s = symbol.strip().upper().lstrip("us")
        p = _gtimg_raw(f"us{s}")   # 完整版，不带 s_
        if not p or p[3] in ("", "0"):
            return f"查询失败: 未找到美股 {s}"
        # 美股完整版字段索引（已对真实返回交叉验证）：
        # [3]现价 [4]昨收 [31]涨跌额 [32]涨跌幅% [33]最高 [34]最低
        # [37]成交额(USD) [39]市盈率 [45]总市值(亿美元) [47]EPS
        # [48][49]52周高低
        cap = float(p[45])
        cap_str = f"{cap/10000:.2f}万亿美元" if cap >= 10000 else f"{cap:.1f}亿美元"
        return (f"{p[1]}({s}) 现价 {p[3]} {p[35]}，涨跌 {p[31]}({p[32]}%)，"
                f"今日最高 {p[33]} 最低 {p[34]}，"
                f"市盈率 {p[39]}，EPS {p[47]}，总市值 {cap_str}，"
                f"52周区间 {p[49]}~{p[48]}，"
                f"行情时间 {p[30]}（腾讯行情接口，美股数据延时约15分钟）")
    except Exception as e:
        return f"查询失败: {e}"

@mcp.tool()
def get_us_stock_history(symbol: str, days: int = 20) -> str:
    """获取美股个股历史行情（前复权）。symbol 如 AAPL, TSLA, NVDA。
    days 为交易日数量：≤800 返回日K线（约3年），≤1500 返回周K线，
    更大返回月K线。数据截至最近一个交易日。"""
    try:
        s = symbol.strip().upper().lstrip("us")
        for suffix in (".OQ", ".N"):
            try:
                return _history_tool(f"us{s}{suffix}", days, s)
            except ValueError:
                continue
        return f"查询失败: {s} 未找到K线数据"
    except Exception as e:
        return f"查询失败: {e}"

# ============================================================
# 三、现货贵金属（黄金 / 白银）
# ============================================================

def _get_spot_from_sina() -> dict:
    """直接调用新浪接口获取现货金银（兜底）"""
    url = "https://hq.sinajs.cn/list=hf_XAU,hf_XAG"
    headers = {
        "Referer": "https://finance.sina.com.cn",
        "User-Agent": "Mozilla/5.0"
    }
    try:
        resp = requests.get(url, headers=headers, timeout=5)
        resp.encoding = "gbk"
        data = {}
        for line in resp.text.strip().split("\n"):
            if "hf_XAU" in line:
                parts = line.split("=")[1].strip('";\n').split(",")
                if len(parts) > 8:
                    data["XAU"] = {
                        "name": "伦敦金(现货黄金)",
                        "price": parts[0],
                        "change": parts[1],
                        "change_pct": parts[2],
                        "bid": parts[3],
                        "ask": parts[4],
                        "high": parts[5],
                        "low": parts[6],
                        "open": parts[7],
                        "prev_close": parts[8],
                    }
            elif "hf_XAG" in line:
                parts = line.split("=")[1].strip('";\n').split(",")
                if len(parts) > 8:
                    data["XAG"] = {
                        "name": "伦敦银(现货白银)",
                        "price": parts[0],
                        "change": parts[1],
                        "change_pct": parts[2],
                        "bid": parts[3],
                        "ask": parts[4],
                        "high": parts[5],
                        "low": parts[6],
                        "open": parts[7],
                        "prev_close": parts[8],
                    }
        return data
    except Exception:
        return {}


@mcp.tool()
def get_spot_gold_silver() -> str:
    """获取国际现货黄金(伦敦金)和现货白银(伦敦银)的实时价格。
    无需参数。返回最新价、涨跌幅、买卖价、最高最低价。"""
    results = []

    # 方法1：AKShare
    try:
        df = ak.futures_foreign_commodity_realtime(subscribe_list=["XAU", "XAG"])
        if df is not None and not df.empty:
            for _, row in df.iterrows():
                name = row.get("名称", row.get("name", ""))
                price = row.get("最新价", row.get("current_price", "N/A"))
                change_pct = row.get("涨跌幅", row.get("change_percent", "N/A"))
                high = row.get("最高", row.get("high", "N/A"))
                low = row.get("最低", row.get("low", "N/A"))
                bid = row.get("买价", row.get("bid", "N/A"))
                ask = row.get("卖价", row.get("ask", "N/A"))
                results.append(
                    f"📊 {name}\n"
                    f"   最新价: {price} USD/盎司\n"
                    f"   涨跌幅: {change_pct}%\n"
                    f"   最高: {high} | 最低: {low}\n"
                    f"   买价: {bid} | 卖价: {ask}"
                )
        else:
            raise ValueError("AKShare返回空")
    except Exception:
        # 方法2：新浪兜底
        data = _get_spot_from_sina()
        for key, info in data.items():
            results.append(
                f"📊 {info['name']}\n"
                f"   最新价: {info['price']} USD/盎司\n"
                f"   涨跌: {info['change']} ({info['change_pct']}%)\n"
                f"   最高: {info['high']} | 最低: {info['low']}\n"
                f"   买价: {info['bid']} | 卖价: {info['ask']}\n"
                f"   今开: {info['open']} | 昨收: {info['prev_close']}"
            )

    return "\n\n".join(results) if results else "❌ 所有数据源均失败"


@mcp.tool()
def get_spot_gold_silver_history(
        symbol: str = "XAU",
        start_date: str = "2026-01-01",
        end_date: str = "2026-08-24"
) -> str:
    """获取现货黄金或白银的历史K线。
    symbol: XAU(伦敦金) / XAG(伦敦银) / Au99.99(上金所黄金) / Ag(T+D)(上金所白银)
    start_date / end_date: YYYY-MM-DD
    返回最近20条日K线。"""
    try:
        if symbol.upper() in ("XAU", "XAG"):
            df = ak.futures_foreign_hist(symbol=symbol.upper())
            if df.empty:
                return f"无 {symbol} 历史数据"
            df.columns = [c.lower() for c in df.columns]
            date_col = "date" if "date" in df.columns else df.columns[0]
            df[date_col] = pd.to_datetime(df[date_col])
            mask = (df[date_col] >= start_date) & (df[date_col] <= end_date)
            df_filtered = df[mask]
            if df_filtered.empty:
                return f"{symbol} 在 {start_date}~{end_date} 无数据"
            recent = df_filtered.tail(20)
            name = "伦敦金(现货黄金)" if symbol.upper() == "XAU" else "伦敦银(现货白银)"
            lines = [f"📈 {name} 历史K线 (最近{len(recent)}条):\n"]
            lines.append(f"{'日期':<12}{'开盘':>10}{'最高':>10}{'最低':>10}{'收盘':>10}")
            lines.append("-" * 56)
            for _, r in recent.iterrows():
                lines.append(
                    f"{r[date_col].strftime('%Y-%m-%d'):<12}"
                    f"{r.get('open','N/A'):>10}{r.get('high','N/A'):>10}"
                    f"{r.get('low','N/A'):>10}{r.get('close','N/A'):>10}"
                )
            return "\n".join(lines)

        elif symbol in ("Au99.99", "Ag(T+D)"):
            s = start_date.replace("-", "")
            e = end_date.replace("-", "")
            df = ak.spot_hist_sge(symbol=symbol, start_date=s, end_date=e)
            if df.empty:
                return f"上金所 {symbol} 无数据"
            recent = df.tail(20)
            lines = [f"📈 上金所 {symbol} (最近{len(recent)}条):\n"]
            for _, r in recent.iterrows():
                lines.append(f"  {r.to_dict()}")
            return "\n".join(lines)
        else:
            return f"不支持: {symbol}\n可选: XAU / XAG / Au99.99 / Ag(T+D)"
    except Exception as e:
        return f"查询失败: {e}"


@mcp.tool()
def get_domestic_gold_silver() -> str:
    """获取国内上海黄金交易所现货金银价格（人民币计价）。
    无需参数。"""
    try:
        df = ak.spot_golden_benchmark_sge()
        results = ["🇨🇳 上海黄金交易所:\n"]
        if df is not None and not df.empty:
            latest = df.tail(3)
            for _, r in latest.iterrows():
                results.append(f"  {r.to_dict()}")
        return "\n".join(results)
    except Exception as e:
        return f"查询失败: {e}"

# ============================================================
# 四、全球股市
# ============================================================

@mcp.tool()
def get_global_indices() -> str:
    """获取全球主要股指实时行情（美股、港股、欧洲、亚太等）"""
    try:
        global_codes = {
            "usDJI": "道琼斯",
            "usIXIC": "纳斯达克",
            "usINX": "标普500",
            "hkHSI": "恒生指数",
            "hkHSTECH": "恒生科技",
            "jjN225": "日经225",
            "deDAX": "德国DAX",
            "ukFTSE": "英国富时100",
        }
        codes_str = ",".join(global_codes.keys())
        url = f"http://qt.gtimg.cn/q={codes_str}"
        resp = requests.get(url, timeout=10)
        resp.encoding = "gbk"
        text = resp.text.strip()

        lines = ["🌍 全球主要股指实时行情"]
        lines.append(f"{'指数名称':<12} {'最新价':>12} {'涨跌额':>12} {'涨跌幅':>8}")
        lines.append("-" * 50)

        for line in text.split(";"):
            line = line.strip()
            if not line or '="' not in line:
                continue
            raw = line.split('="')[1].rstrip('"')
            fields = raw.split("~")
            if len(fields) < 33:
                continue
            name = fields[1]
            try:
                price = float(fields[3]) if fields[3] else 0
                change = float(fields[31]) if fields[31] else 0   # 全球指数涨跌额在[31]
                pct = float(fields[32]) if fields[32] else 0      # 全球指数涨跌幅在[32]
            except (ValueError, IndexError):
                continue
            sign = "+" if change >= 0 else ""
            lines.append(f"{name:<12} {price:>12.2f} {sign}{change:>11.2f} {sign}{pct:>7.2f}%")

        return "\n".join(lines)
    except Exception as e:
        return f"查询失败: {e}"




# ============================================================
# 五、债市
# ============================================================

@mcp.tool()
def get_bond_yields_cn_us() -> str:
    """获取中美两国国债收益率对比（含各期限利差）。
    无需参数。返回中国10Y、美国10Y、中美利差。"""
    try:
        df = ak.bond_zh_us_rate()
        if df.empty:
            return "无数据"
        recent = df.tail(5)
        lines = ["📊 中美国债收益率 (最近5期):\n"]
        for _, r in recent.iterrows():
            lines.append(
                f"  {r.get('日期', '')} | "
                f"中国10Y: {r.get('中国国债收益率10年', 'N/A')}% | "
                f"美国10Y: {r.get('美国国债收益率10年', 'N/A')}% | "
                f"利差: {r.get('中美利差', 'N/A')}%"
            )
        return "\n".join(lines)
    except Exception as e:
        return f"查询失败: {e}"


@mcp.tool()
def get_global_bonds(country: str = "美国") -> str:
    """获取全球主要国家政府债券收益率。
    country: 美国 / 中国 / 日本 / 德国 / 英国 / 法国 等"""
    try:
        df = ak.bond_investing_global(country=country)
        if df.empty:
            return f"未找到 {country} 债券数据"
        lines = [f"📊 {country} 政府债券收益率:\n"]
        for _, r in df.head(10).iterrows():
            lines.append(
                f"  {r.get('名称', '')}: "
                f"收益率 {r.get('收益率', 'N/A')}% | "
                f"涨跌 {r.get('涨跌幅', 'N/A')}%"
            )
        return "\n".join(lines)
    except Exception as e:
        return f"查询失败: {e}"

# ============================================================
# 六、外汇
# ============================================================

@mcp.tool()
def get_forex_rates(pairs: str = "USD/CNY,EUR/USD,GBP/USD,USD/JPY") -> str:
    """获取主要外汇货币对实时汇率。
    pairs: 逗号分隔的货币对，如 USD/CNY,EUR/USD,GBP/USD
    """
    try:
        pair_list = [p.strip().upper() for p in pairs.split(",")]

        # 新浪外汇代码映射
        sina_codes = {
            "USD/CNY": "fx_susdcny",
            "EUR/USD": "fx_seurusd",
            "GBP/USD": "fx_sgbpusd",
            "USD/JPY": "fx_susdjpy",
            "EUR/CNY": "fx_seurcny",
            "GBP/CNY": "fx_sgbpcny",
            "AUD/USD": "fx_saudusd",
            "USD/CHF": "fx_suschf",
            "USD/CAD": "fx_susdcad",
            "NZD/USD": "fx_snzdusd",
        }

        # 收集需要查询的代码
        needed_codes = []
        code_to_pair = {}
        for pair in pair_list:
            code = sina_codes.get(pair)
            if code:
                needed_codes.append(code)
                code_to_pair[code] = pair

        if not needed_codes:
            return "不支持的货币对，当前支持: " + ", ".join(sina_codes.keys())

        # 请求新浪行情接口
        codes_str = ",".join(needed_codes)
        url = f"https://hq.sinajs.cn/list={codes_str}"
        headers = {"Referer": "https://finance.sina.com.cn"}
        resp = requests.get(url, headers=headers, timeout=10)
        resp.encoding = "gbk"
        text = resp.text.strip()

        lines = ["💱 外汇实时汇率:\n"]
        lines.append(f"{'货币对':<12} {'最新价':>12} {'涨跌额':>12} {'涨跌幅':>10}")
        lines.append("-" * 50)
        found = 0

        for line in text.split("\n"):
            line = line.strip()
            if not line or '="' not in line:
                continue

            # 提取对应的货币对
            var_part = line.split("=")[0]  # var hq_str_fx_susdcny
            code_key = var_part.split("hq_str_")[1] if "hq_str_" in var_part else ""
            pair = code_to_pair.get(code_key, "未知")

            # 解析数据
            raw = line.split('="')[1].rstrip('";')
            fields = raw.split(",")
            if len(fields) < 12:
                continue

            try:
                price = float(fields[1])       # 最新价
                change = float(fields[10])     # 涨跌额
                pct = float(fields[11])        # 涨跌幅%
            except (ValueError, IndexError):
                continue

            if price > 0:
                sign = "+" if change >= 0 else ""
                # JPY保留2位小数，其他保留4位
                decimals = 2 if "JPY" in pair else 4
                lines.append(f"{pair:<12} {price:>12.{decimals}f} {sign}{change:>11.4f} {sign}{pct:>9.4f}%")
                found += 1

        return "\n".join(lines) if found > 0 else "未获取到汇率数据"
    except Exception as e:
        return f"查询失败: {e}"


# ============================================================
# 七、宏观经济
# ============================================================

@mcp.tool()
def get_macro_data(country: str = "china", indicator: str = "cpi") -> str:
    """获取宏观经济数据。
    country: china / usa
    indicator: gdp / cpi / pmi / m2 / unemployment / interest_rate / non_farm / fx_reserves
    返回最近6期数据。"""
    func_map = {
        ("china", "gdp"): ak.macro_china_gdp,
        ("china", "cpi"): ak.macro_china_cpi,
        ("china", "pmi"): ak.macro_china_pmi,
        ("china", "m2"): ak.macro_china_m2,
        ("china", "fx_reserves"): ak.macro_china_fx_reserves,
        ("usa", "cpi"): ak.macro_usa_cpi,
        ("usa", "gdp"): ak.macro_usa_gdp,
        ("usa", "unemployment"): ak.macro_usa_unemployment_rate,
        ("usa", "interest_rate"): ak.macro_usa_interest_rate,
        ("usa", "non_farm"): ak.macro_usa_non_farm,
    }
    func = func_map.get((country.lower(), indicator.lower()))
    if not func:
        return f"不支持: country={country}, indicator={indicator}\n支持: {list(func_map.keys())}"
    try:
        df = func()
        if df.empty:
            return "无数据"
        recent = df.tail(6)
        lines = [f"📊 {country.upper()} {indicator.upper()} (最近6期):\n"]
        for _, r in recent.iterrows():
            lines.append(f"  {r.to_dict()}")
        return "\n".join(lines)
    except Exception as e:
        return f"查询失败: {e}"

def _gtimg_raw(code: str) -> list:
    """调腾讯行情接口，返回 ~ 分隔的字段列表。失败抛异常。"""
    r = requests.get(f"https://qt.gtimg.cn/q={code}" , timeout=5)
    r.encoding = "gbk"
    if "none_match" in r.text or '="' not in r.text:
        raise ValueError(f"行情接口无此代码: {code}")
    return r.text.split('"')[1].split("~")

def _kline_to_text(code_label: str, rows: list, label: str) -> str:
    lines = [f"{r[0]} 开{r[1]} 收{r[2]} 高{r[3]} 低{r[4]} 量{r[5]}"
             for r in rows]
    return (f"{code_label} 最近{len(rows)}条{label}（前复权，腾讯行情接口，"
            f"数据截至 {rows[-1][0]}）：\n" + "\n".join(lines))


def _history_tool(code: str, days: int, code_label: str) -> str:
    """跨度自适应周期的历史K线公共逻辑。"""
    days = max(5, min(days, 2500))
    if days <= 800:
        period, label = "day", "日K线"      # ≤约3.3年，保留日内节奏细节
    elif days <= 1500:
        period, label = "week", "周K线"     # 3~30年
    else:
        period, label = "month", "月K线"    # 更久/上市以来
    rows = _gtimg_kline(code, days, period)
    return _kline_to_text(code_label, rows, label)


def _gtimg_kline(code: str, n: int, period: str = "day",
                 fq: str = "qfq", start: str = "2000-01-01") -> list:
    """腾讯K线接口。period: day/week/month。返回最近 n 条 [(日期,开,收,高,低,量)]"""
    count = min(n + 5, 2000)   # 接口硬上限2000，超了报 param error
    url = (f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
           f"?param={code},{period},{start},,{count},{fq}")
    d = requests.get(url, timeout=10).json()
    if not isinstance(d.get("data"), dict):
        raise ValueError("K线接口参数错误")
    key = list(d["data"].keys())[0]
    rows = (d["data"][key].get(f"{fq}{period}")
            or d["data"][key].get(period) or [])
    if not rows:
        raise ValueError(f"K线接口无数据: {code} {period}")
    return [r[:6] for r in rows[-n:]]

# ============================================================
# 启动
# ============================================================

if __name__ == "__main__":
    mcp.run(transport="stdio")

