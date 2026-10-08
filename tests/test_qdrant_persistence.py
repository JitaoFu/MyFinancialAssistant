"""阶段5持久化验证脚本（v3：注入 OpenMP 环境变量 + 断线自动重试）。

用法: python test_persistence.py
前置: Docker 里 Qdrant 容器在跑
"""

import asyncio
import os
import re
import sys
import time
from pathlib import Path

from fastmcp import Client
from mcp.shared.exceptions import McpError

# ================== 配置区（只用确认这里三行） ==================
SERVER_SCRIPT = "./my_financial_assistant/core/mcp_services/mcp_servers/rag_server.py"
TEST_DOC = str(Path(__file__).resolve().parent / "fixtures" / "test_persistence_doc.md")
SEARCH_KEYWORD = "蓝色海豚条款"
# ===============================================================

READY_TIMEOUT = 300  # 等解析完成的最长秒数

# 进行中的状态词（中英文都覆盖）
BUSY_WORDS = ("解析中", "处理中", "排队", "进行中",
              "parsing", "pending", "queued", "processing", "running")

# 关键修复：Windows 上 torch 重复加载 OpenMP DLL 会偶发硬崩溃
EXTRA_ENV = {
    "KMP_DUPLICATE_LIB_OK": "TRUE",
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
}


MAX_RETRY = 3  # 单次工具调用最大重试次数


def make_client() -> Client:
    config = {
        "mcpServers": {
            "rag_helper": {
                "command": sys.executable,
                "args": [SERVER_SCRIPT],
                "env": {
                    **os.environ,
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    **EXTRA_ENV,
                },
            }
        }
    }
    return Client(config)


def text_of(res) -> str:
    if isinstance(res, str):
        return res
    if hasattr(res, "content") and res.content:
        return res.content[0].text
    return str(res)


async def call_tool(name: str, args: dict | None = None) -> str:
    """调用工具；连接断了就整个重开 client 重试（server 崩溃后每次都是新进程）。"""
    last_err = None
    for attempt in range(1, MAX_RETRY + 1):
        try:
            async with make_client() as client:
                res = await client.call_tool(name, args or {})
                return text_of(res)
        except (McpError, Exception) as e:  # 连接断开/进程崩溃都算
            last_err = e
            print(f"      ⚠️ 调用 {name} 失败（第 {attempt}/{MAX_RETRY} 次）: {e}，3 秒后重试")
            await asyncio.sleep(3)
    raise RuntimeError(f"工具 {name} 重试 {MAX_RETRY} 次仍失败") from last_err


async def run_phase(phase: str) -> str:
    tools = await call_tool("__list_tools__") if False else None  # 占位，见下

    # 1. 列工具（顺带验证 server 能起）
    async with make_client() as client:
        tools = await client.list_tools()
    print(f"[{phase}] 工具列表: {[t.name for t in tools]}")

    if phase == "first":
        # 2. 上传
        up = await call_tool("upload_document", {"file_path": TEST_DOC})
        print(f"[{phase}] upload -> {up}")

        # 3. 抠 doc_id
        m = re.search(r"doc_id[\"']?\s*[:=]\s*[\"']?([A-Za-z0-9_\-\.]+)", up)
        if not m:
            print(f"[{phase}] ❌ 提取不到 doc_id，停止")
            return up
        doc_id = m.group(1)
        print(f"[{phase}] doc_id = {doc_id}")

        # 4. 轮询解析状态
        deadline = time.time() + READY_TIMEOUT
        while time.time() < deadline:
            st = await call_tool("get_ingest_status", {"doc_id": doc_id})
            print(f"[{phase}] status -> {st[:200]}")
            low = st.lower()
            if "失败" in st or "failed" in low or "error" in low:
                print(f"[{phase}] ❌ 解析失败，停止")
                return st
            if not any(w in low for w in BUSY_WORDS):
                print(f"[{phase}] ✅ 解析完成")
                break
            await asyncio.sleep(5)
        else:
            print(f"[{phase}] ⚠️ 等待超时，继续往下验证")

    # 5. search（两个阶段都执行）
    sr = await call_tool("search", {"query": SEARCH_KEYWORD, "top_k": 5})
    print(f"[{phase}] search('{SEARCH_KEYWORD}') -> {sr[:500]}")
    return sr


async def main():
    print("=" * 60)
    print("阶段一：上传 + 入库 + 首次检索")
    print("=" * 60)
    sr_first = await run_phase("first")

    print("\n>>> server 已被终止，3 秒后重启 <<<")
    await asyncio.sleep(3)

    print("=" * 60)
    print("阶段二：重启 server，验证数据还在")
    print("=" * 60)
    sr_restart = await run_phase("restart")

    print("\n" + "=" * 60)
    print("结论")
    print("=" * 60)
    ok1 = SEARCH_KEYWORD in sr_first
    ok2 = SEARCH_KEYWORD in sr_restart
    print(f"首次检索命中: {'✅' if ok1 else '❌'}")
    print(f"重启后检索命中: {'✅' if ok2 else '❌'}")

    if ok1 and ok2:
        print("\n🎉 持久化验证通过，收工！")
    elif ok1 and not ok2:
        print("\n⚠️ 重启后搜不到 —— 检查 Qdrant 容器是否还在跑 (docker ps)")
    else:
        print("\n⚠️ 首次就没搜到 —— 把上面的完整输出贴出来排查")


if __name__ == "__main__":
    asyncio.run(main())
