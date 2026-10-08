# eval/complete_rate_eval.py
# 用法（在项目根目录、开发环境里）:
#   python eval/complete_rate_eval.py baseline
#   python eval/complete_rate_eval.py after_patch

import asyncio
import csv
import json
import sys
import time
from datetime import date
from pathlib import Path

# 让脚本从项目根目录跑也能找到包
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from my_financial_assistant.agent.simple_react_agent import SimpleReActAgent
from my_financial_assistant.core.llm import LLMCore
from my_financial_assistant.core.mcp_services.mcp_clients.search_client import create_search_client
from complete_rate_questions import QUESTIONS, FAIL_MARKERS


def auto_judge(answer: str, category: str, n_s: int) -> str:
    """三级状态：PASS自动 / FAIL自动 / REVIEW需人工"""
    if not answer or not answer.strip():
        return "FAIL: 空回复"
    for marker in FAIL_MARKERS:
        if marker in answer:
            return f"FAIL: {marker}"
    if category == "concept" and n_s > 0:
        return "REVIEW"  # 概念题调了工具，标记出来人工看是否合理
    return "REVIEW"      # 其余全部人工复核（数值对不对只能人看日志）


async def run_one(agent: SimpleReActAgent, question: str) -> dict:
    start = time.time()
    answer = await agent.run(question)
    duration = round(time.time() - start, 1)
    history = agent.get_history()
    n_s = sum(1 for m in history if m.get("role") == "tool")
    n_iters = sum(1 for m in history if m.get("role") == "assistant")
    return {
        "answer_preview": answer[:800],
        "duration_s": duration,
        "n_s": n_s,
        "n_llm_rounds": n_iters,
    }


async def main(tag: str):
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    jsonl_path = out_dir / f"{tag}_{date.today()}.jsonl"
    csv_path = out_dir / f"{tag}_{date.today()}_review.csv"

    llm = LLMCore()
    mcp_client = create_search_client()

    rows = []
    async with mcp_client:
        agent = SimpleReActAgent(name=f"eval-{tag}", llm=llm, mcp_client=mcp_client)
        for category, questions in QUESTIONS.items():
            for i, q in enumerate(questions):
                qid = f"{category[:2]}-{i+1:02d}"
                print(f"\n{'='*60}\n▶ [{qid}] {q}\n{'='*60}")
                agent.reset()  # 毅题独立，避免跨题污染
                try:
                    info = await run_one(agent, q)
                except Exception as e:
                    # 流中途断掉等极端异常：记为失败，不中断整批
                    info = {"answer_preview": "", "duration_s": 0, "n_s": 0, "n_llm_rounds": 0}
                    info["status"] = f"FAIL: 异常 {type(e).__name__}: {e}"
                else:
                    info["status"] = auto_judge(info["answer_preview"], category, info["n_s"])

                row = {"qid": qid, "category": category, "question": q, **info}
                rows.append(row)
                print(f"\n⏱ {info['duration_s']}s | 工具x{info['n_s']} | 判定: {info['status']}")

        # 一次性写入（覆盖模式，重跑不重复）
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ===== 人工复核模板 =====
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["qid", "category", "question", "auto_status", "human_verdict(对/错/部分对)", "备注"])
        for r in rows:
            writer.writerow([r["qid"], r["category"], r["question"], r["status"], "", ""])

    # ===== 汇总 =====
    n_fail = sum(1 for r in rows if r["status"].startswith("FAIL"))
    n_review = sum(1 for r in rows if r["status"] == "REVIEW")
    print(f"\n{'='*60}\n📊 [{tag}] 完成 {len(rows)} 题")
    print(f" 自动FAIL: {n_fail} | 待人工复核: {n_review}")
    print(f" 明细: {jsonl_path}\n 复核表: {csv_path}")

    # ===== 耗时统计 =====
    durations = sorted(r["duration_s"] for r in rows if r["duration_s"] > 0)
    n = len(durations)
    if n:
        print("\n⏱ 耗时统计（秒）：")
        print(f"   有效样本: {n}")
        print(f"   均值:   {round(sum(durations)/n, 1)}")
        print(f"   中位数: {durations[n//2]}")
        print(f"   P95:    {durations[min(int(n*0.95), n-1)]}")
        print(f"   最慢:   {durations[-1]}")

    # ===== 按类别均值 =====
    print("\n按类别均值：")
    for cat in QUESTIONS:
        ds = [r["duration_s"] for r in rows if r["category"] == cat and r["duration_s"] > 0]
        if ds:
            print(f"   {cat}: {round(sum(ds)/len(ds), 1)}s (n={len(ds)})")

    print("\n下一步：打开复核表逐题填 human_verdict，完成率 = (对+部分对可接受)/总数")


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    asyncio.run(main(tag))
