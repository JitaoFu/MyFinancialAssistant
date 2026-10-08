# tools/smoke_mcp_knowledge.py
"""端到端验证：agent 使用的 MCP 客户端 → rag_server 知识库工具链路。

流程：连接（含 rag_server 模型预热）→ list_tools 确认工具挂载
→ upload_document 入库建信招募书 → 轮询 get_ingest_status
→ search 检索验证 → delete_document 清理现场。

用法（项目根目录；确保 venv 的 Scripts 在 PATH 里，否则子进程找不到 python）：
    python tools/smoke_mcp_knowledge.py            # 全流程（入库+检索+删除）
    python tools/smoke_mcp_knowledge.py --keep     # 入库后保留文档
"""
import asyncio
import re
import sys
import time

PDF_PATH = "data/documents/A股ETF建信招募书.PDF"   # 四份招募书里最小的一份（673K）
TEST_QUERY = "该基金的业绩比较基准是什么？"   # 招募书必有条款


def find_tool(names, suffix):
    """多服务器挂载时工具名带前缀（knowledge_helper_xxx），做兼容查找。"""
    for n in names:
        if n in (f"knowledge_helper_{suffix}", suffix):
            return n
    return None


async def main():
    from my_financial_assistant.core.mcp_services.mcp_clients.search_client import (
        create_search_client,
    )

    keep = "--keep" in sys.argv
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    client = create_search_client()
    async with client:
        log("✅ 三个 MCP server 全部连接成功（rag_server 预热完毕）")

        tools = await client.list_tools()
        names = [t.name for t in tools]
        log(f"工具清单（{len(names)} 个）: {names}")

        t_upload = find_tool(names, "upload_document")
        t_status = find_tool(names, "get_ingest_status")
        t_search = find_tool(names, "search")
        t_delete = find_tool(names, "delete_document")
        missing = [s for s, t in [("upload_document", t_upload), ("get_ingest_status", t_status),
                                  ("search", t_search), ("delete_document", t_delete)] if not t]
        if missing:
            log(f"❌ knowledge 工具缺失: {missing}")
            sys.exit(1)
        log(f"✅ 知识库工具已挂载: {t_upload} / {t_status} / {t_search} / {t_delete}")

        # 入库前先看一眼现有文档
        r = await client.call_tool(find_tool(names, "list_documents"), {})
        log(f"list_documents:\n{r.content[0].text}")

        # 上传（异步，立即返回）
        r = await client.call_tool(t_upload, {"file_path": PDF_PATH, "doc_type": "fund_prospectus"})
        reply = r.content[0].text
        log(f"upload_document → {reply}")
        m = re.search(r"doc_id=([0-9a-f]{8})", reply)
        if not m:
            log("❌ 上传回执里没解析到 doc_id")
            sys.exit(1)
        doc_id = m.group(1)

        # 轮询入库状态（多服务器代理层偶发 ToolError，允许重试）
        deadline = time.time() + 240
        while time.time() < deadline:
            await asyncio.sleep(5)
            try:
                r = await client.call_tool(t_status, {"doc_id": doc_id})
            except Exception as e:
                log(f"⚠️ 轮询瞬断（重试）: {type(e).__name__}: {str(e)[:80]}")
                continue
            status_text = r.content[0].text
            log(f"get_ingest_status → {status_text.splitlines()[0]}")
            if "ready" in status_text:
                break
            if "失败" in status_text:
                log(f"❌ 入库失败:\n{status_text}")
                sys.exit(1)
        else:
            log("❌ 等待入库超时")
            sys.exit(1)

        # 检索验证（同样允许瞬断重试）
        answer = None
        for attempt in range(3):
            try:
                r = await client.call_tool(t_search, {"query": TEST_QUERY, "top_k": 3})
                answer = r.content[0].text
                break
            except Exception as e:
                log(f"⚠️ search 瞬断（第 {attempt + 1} 次）: {type(e).__name__}: {str(e)[:80]}")
                await asyncio.sleep(3)
        if answer is None:
            log("❌ search 连续失败")
            sys.exit(1)
        log(f"search({TEST_QUERY!r}) 返回:\n{answer[:600]}")

        # 清理
        if keep:
            log(f"--keep 指定，保留 doc_id={doc_id}（可用 list_documents 查看）")
        else:
            r = await client.call_tool(t_delete, {"doc_id": doc_id})
            log(f"delete_document → {r.content[0].text}")

        log("✅ 端到端链路验证完成")


if __name__ == "__main__":
    asyncio.run(main())
