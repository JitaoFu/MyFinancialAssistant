# tools/ingest_kb.py
"""知识库正式入库 + 跨进程可见性验证（走 MCP 客户端，与 agent 同一条链路）。

用法（项目根目录；MCP 模式需确保 venv 的 Scripts 在 PATH 里）：
    python tools/ingest_kb.py --direct --prospectuses    # 批量正式入库（直连 pipeline，推荐）
    python tools/ingest_kb.py 文件1.PDF 文件2.PDF ...    # 走 MCP 链路入库（单份演示用）
    python tools/ingest_kb.py --verify                   # 新进程验证：列表 + 抽样检索

--verify 必须单独跑一次（新进程 = 新的 rag_server），才能证明
Qdrant + BM25 pickle 持久化生效、agent 启动后看得见已入库文档。
"""
import ast
import asyncio
import glob
import json
import re
import sys
import time

PROSPECTUSES = [
    "data/documents/A股ETF建信招募书.PDF",
    "data/documents/大成优选混合型证券投资基金LOF招募书.PDF",
    "data/documents/大成恒生指数LOF招募书.PDF",
    "data/documents/易方达黄金主题LOF招募书.PDF",
]

_t0 = time.time()


def log(msg):
    print(f"[{time.time() - _t0:6.1f}s] {msg}", flush=True)


def find_tool(names, suffix):
    for n in names:
        if n in (f"knowledge_helper_{suffix}", suffix):
            return n
    raise RuntimeError(f"知识库工具 {suffix} 未挂载，当前工具: {names}")


async def call_with_retry(client, tool, args, retries=5, interval=3):
    """多服务器代理层偶发瞬断（ClosedResourceError），重试兜底。"""
    for i in range(retries):
        try:
            r = await client.call_tool(tool, args)
            return r.content[0].text
        except Exception as e:
            if i == retries - 1:
                raise
            log(f"⚠️ {tool} 瞬断（第 {i + 1} 次）: {type(e).__name__}，{interval}s 后重试")
            await asyncio.sleep(interval)


async def ingest(files):
    from my_financial_assistant.core.mcp_services.mcp_clients.search_client import (
        create_search_client,
    )

    client = create_search_client()
    async with client:
        names = [t.name for t in await client.list_tools()]
        t_upload = find_tool(names, "upload_document")
        t_status = find_tool(names, "get_ingest_status")
        t_list = find_tool(names, "list_documents")
        log(f"✅ 已连接（rag_server 预热完毕），准备入库 {len(files)} 份文档")

        # 全部先提交（server 端单线程串行解析，自动排队）
        doc_ids = {}
        for f in files:
            reply = await call_with_retry(client, t_upload,
                                          {"file_path": f, "doc_type": "fund_prospectus"})
            m = re.search(r"doc_id=([0-9a-f]{8})", reply)
            if not m:
                log(f"❌ {f}: 上传回执异常: {reply}")
                continue
            doc_ids[f] = m.group(1)
            log(f"已受理: {f} → doc_id={m.group(1)}")

        # 逐份轮询到终态
        deadline = time.time() + 240
        pending = dict(doc_ids)
        while pending and time.time() < deadline:
            await asyncio.sleep(5)
            for f, did in list(pending.items()):
                txt = await call_with_retry(client, t_status, {"doc_id": did})
                first_line = txt.splitlines()[0]
                if "ready" in txt:
                    log(f"✅ {first_line}  ({f})")
                    del pending[f]
                elif "失败" in txt:
                    log(f"❌ {f} 入库失败:\n{txt}")
                    del pending[f]
        if pending:
            log(f"❌ 超时未完成: {list(pending)}")
            sys.exit(1)

        log("当前知识库:")
        print(await call_with_retry(client, t_list, {}))


def ingest_direct(files):
    """直连 pipeline 入库（批量正式入库的推荐路径）。

    不走 MCP：rag_server 在多文档连续解析的重负载下，事件循环可能被
    docling 的 GIL 饥饿拖垮、代理层拆会话（ClosedResourceError）。
    入库是低频运维动作，离线索引 vs 在线查询分离更稳；
    Qdrant + BM25 pickle 都持久化，agent 侧的 rag_server 启动后自然可见。
    """
    from my_financial_assistant.core.rag.document_process_pipeline import (
        DocumentProcessPipeline,
    )

    log("直连 pipeline 模式（模型加载中…）")
    pipeline = DocumentProcessPipeline()
    log("✅ pipeline 就绪，开始逐份入库")
    for f in files:
        t = time.time()
        result = pipeline.process(f, doc_type="fund_prospectus")
        status = result.get("status", "")
        if status == "success":
            log(f"✅ {f}: {result.get('chunk_count')} 块，耗时 {time.time() - t:.0f}s")
        else:
            log(f"❌ {f}: {status}")
            sys.exit(1)


async def verify():
    from my_financial_assistant.core.mcp_services.mcp_clients.search_client import (
        create_search_client,
    )

    client = create_search_client()
    async with client:
        names = [t.name for t in await client.list_tools()]
        t_list = find_tool(names, "list_documents")
        t_search = find_tool(names, "search")
        log("✅ 新进程已连接（验证持久化：本次 rag_server 是全新启动的）")
        print(await call_with_retry(client, t_list, {}))

        # 每份招募书抽 2 题，检查 evidence 锚点是否出现在检索结果里
        total = hit = 0
        for f in sorted(glob.glob("eval/questions/eval_*.json")):
            questions = json.load(open(f, encoding="utf-8"))
            if isinstance(questions, dict):
                questions = questions["questions"]
            for q in questions[:2]:
                anchors = q["evidence"]
                if isinstance(anchors, str):
                    anchors = ast.literal_eval(anchors)
                resp = await call_with_retry(
                    client, t_search, {"query": q["question"], "top_k": 5})
                ok = any(a in resp for a in anchors)
                total += 1
                hit += ok
                log(f"{'✅' if ok else '❌'} {q['id']} {q['question'][:30]}… "
                    f"锚点={'命中' if ok else '未中'}")
        log(f"抽样检索: {hit}/{total} 锚点命中（mini Hit@5，走 MCP 全链路）")
        # 只是体检不是门槛：gold-001 等题在全量评测里就是记录在案的未命中题


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--verify" in args:
        asyncio.run(verify())
    else:
        files = [a for a in args if not a.startswith("--")] or PROSPECTUSES
        if "--direct" in args:
            ingest_direct(files)     # 批量正式入库：直连 pipeline（稳）
        else:
            asyncio.run(ingest(files))   # 走 MCP 链路（单份演示用）
