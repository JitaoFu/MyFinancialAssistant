# -*- coding: utf-8 -*-
"""裸模型对照实验（数据污染排查）——同一套 100 题，不挂任何工具直接问 LLM。

动机：生成层 v3 评测中，40 题"检索未命中（逐字锚点口径）但答案正确"，
报告归因于"LLM 凭改写后的相关内容/自身知识答对"。但招募书是公开监管文件，
可能存在于模型训练语料中——这 40 题有多少是 RAG 的功劳、多少是模型背答案？

方法：同一套 100 题、同一 v2 文档前缀口径，不挂任何工具直接问裸模型，
用与主线完全相同的 hybrid 判分（锚点命中免裁判，否则 LLM 裁判）。

解读：
  - 裸模型答对率远低于 98% → 生成质量主要来自 RAG 管线，污染不成立
  - 裸模型在"检索未命中但答对"的题上也能答对 → 这部分分数含记忆水分，需扣减口径

用法（项目根目录，PATH 含 venv Scripts）：
    .financial_assistant/Scripts/python.exe eval/run_bare_llm_eval.py --limit 10 --tag pilot
    .financial_assistant/Scripts/python.exe eval/run_bare_llm_eval.py --tag full   # 断点续跑同命令

报告：eval/reports/bare_llm_{tag}.jsonl（逐题明细）+ bare_llm_{tag}_summary.md
"""
import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

from run_answer_eval import load_questions, llm_judge  # noqa: E402

REPORTS_DIR = EVAL_DIR / "reports"
CONCURRENCY = 8          # 同时进行的 LLM 调用数（答案 + 裁判共享）
MAX_RETRIES = 3


async def ask_bare(llm, question: str, sem: asyncio.Semaphore) -> str:
    """不挂工具直接问。重试 3 次，耗尽返回错误标记（计入"错误"）。"""
    messages = [{"role": "user", "content": question}]
    for attempt in range(MAX_RETRIES):
        try:
            async with sem:
                msg = await asyncio.to_thread(llm.chat_all_in_once, messages)
            return (msg.content if msg else "") or ""
        except Exception:
            if attempt == MAX_RETRIES - 1:
                return "[裸模型调用失败]"
            await asyncio.sleep(2 ** attempt)
    return "[裸模型调用失败]"


async def eval_one(llm, q: dict, sem: asyncio.Semaphore) -> dict:
    # v2 口径：补文档上下文，消除"该基金"指代不明（与主线 95%/98% 同口径）
    prompt = f"（本题针对《{q['doc_id']}》）{q['question']}"
    answer = await ask_bare(llm, prompt, sem)

    # hybrid 判分：锚点命中直接算对，否则 LLM 裁判复核
    # （与 run_answer_eval 完全同口径：朴素子串匹配，不做归一化）
    anchor_hit = any(a in answer for a in q["anchors"] if a)
    if anchor_hit:
        verdict, reason = "正确", "锚点命中（免裁判）"
    else:
        verdict, reason = await asyncio.to_thread(
            llm_judge, llm, prompt, q["expected_answer"], answer)

    return {
        "id": q["id"], "doc_id": q["doc_id"], "question": q["question"],
        "expected_answer": q["expected_answer"], "answer": answer,
        "anchor_hit": anchor_hit, "verdict": verdict, "judge_reason": reason,
    }


async def main():
    ap = argparse.ArgumentParser(description="裸模型对照实验（数据污染排查）")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 题（试跑用）")
    ap.add_argument("--tag", default="pilot", help="报告标签；同 tag 重跑自动断点续跑")
    args = ap.parse_args()

    from my_financial_assistant.core.llm import LLMCore
    llm = LLMCore()

    questions = load_questions(limit=args.limit)   # 默认 eval_*.json = 主线 100 题
    out_path = REPORTS_DIR / f"bare_llm_{args.tag}.jsonl"

    # 断点续跑：已完成的 id 跳过
    done = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r
    todo = [q for q in questions if q["id"] not in done]
    print(f"📚 共 {len(questions)} 题，已完成 {len(done)}，本次跑 {len(todo)}", flush=True)

    sem = asyncio.Semaphore(CONCURRENCY)
    BATCH = 16   # 每批并发 8（信号量限流），批间落盘，断点续跑粒度 = 批
    with out_path.open("a", encoding="utf-8") as f:
        for start in range(0, len(todo), BATCH):
            batch = todo[start:start + BATCH]
            results = await asyncio.gather(*[eval_one(llm, q, sem) for q in batch])
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                done[r["id"]] = r
            f.flush()
            print(f"  … 进度 {min(start + BATCH, len(todo))}/{len(todo)}", flush=True)

    results = [done[q["id"]] for q in questions if q["id"] in done]
    counts = {"正确": 0, "部分正确": 0, "错误": 0}
    for r in results:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    n = len(results)
    lines = [
        f"# 裸模型对照实验汇总（{args.tag}，{datetime.now():%Y-%m-%d %H:%M}）",
        "",
        f"- 题数：{n}",
        f"- 正确：{counts['正确']}（{counts['正确'] / n:.0%}）",
        f"- 部分正确：{counts['部分正确']}",
        f"- 错误：{counts['错误']}",
        "",
        "对照：同题集挂 RAG 的 agent v3 口径为 98% 正确。",
        "差值即 RAG 管线对生成质量的真实贡献；",
        "裸模型答对的题（尤其主线中'检索未命中但答对'的 40 题）才涉嫌训练语料记忆。",
    ]
    summary = "\n".join(lines)
    (REPORTS_DIR / f"bare_llm_{args.tag}_summary.md").write_text(summary, encoding="utf-8")
    print("\n" + summary)


if __name__ == "__main__":
    asyncio.run(main())
