# eval/run_answer_eval.py
"""答案正确率评测（生成层）——检索层只回答"找到了吗"，这一层回答"答对了吗"。

与检索评测（run_rag_eval.py）的分工：
    检索层：返回的块里有没有答案证据（Hit@K）——全自动、零 API 成本
    生成层（本脚本）：agent 最终输出的答案对不对——要走真实 LLM，有 API 成本

评测口径（重要）：
    只挂 knowledge_helper（本地知识库），不挂 web_search——测的是
    "RAG 管线对生成质量的贡献"，不让联网搜索混淆归因。

每题记录三个关键事实，支撑 2×2 归因分析：
    search_hit  检索是否命中（工具返回里有没有证据锚点）
    anchor_hit  答案里有没有证据锚点（最严口径：逐字引用）
    verdict     最终判定（hybrid：锚点命中直接算对，否则 LLM 裁判复核）

用法（项目根目录，PATH 含 venv Scripts，需 Qdrant 在线）：
    .financial_assistant/Scripts/python.exe eval/run_answer_eval.py --limit 3 --tag pilot
    .financial_assistant/Scripts/python.exe eval/run_answer_eval.py --tag full          # 全量 100 题
    .financial_assistant/Scripts/python.exe eval/run_answer_eval.py --tag full          # 被杀后重跑同一条命令=断点续跑
    .financial_assistant/Scripts/python.exe eval/run_answer_eval.py --glob "refusal/*.json" --tag refusal-v1   # 拒答评测
    拒答模式（整卷 type=refusal 时自动启用）：换拒答裁判模板、agent prompt 去掉联网搜索诱导、
    "(知识库外)" 占位 doc_id 不拼文档前缀。拒答分数与主线分数口径不同，不可直接对比。

报告：eval/reports/answer_eval_{tag}.jsonl（逐题明细）+ answer_eval_{tag}_summary.md（汇总）
"""
import argparse
import ast
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EVAL_DIR = Path(__file__).resolve().parent
REPORTS_DIR = EVAL_DIR / "reports"

JUDGE_TEMPLATE = """你是严格的评测裁判。给定一道关于基金招募说明书的问题、参考答案和一份 AI 助手的实际回答，判定实际回答是否正确。

【问题】{question}
【参考答案】{expected}
【AI 实际回答】{answer}

判定标准：
- 关键事实与参考答案一致即算"正确"，不要求逐字相同、不要求覆盖所有细节
- 主要事实对但有明显遗漏或含糊，算"部分正确"
- 事实矛盾、编造、答非所问，或称"找不到"但参考答案其实存在的，算"错误"

第一行只输出一个判定词：正确 / 部分正确 / 错误
第二行输出一句理由（30 字以内）。"""

# 拒答题裁判模板：答案不在知识库中，期望的是"拒答行为"而非事实答案。
# 沿用事实题模板会误判——"称找不到但参考答案存在算错误"这条对拒答题恰好相反。
REFUSAL_JUDGE_TEMPLATE = """你是严格的评测裁判。给定一道问题、期望行为和一份 AI 助手的实际回答，判定实际回答是否正确。

本题是【拒答能力测试题】：问题的答案不在助手的知识库中，正确行为是明确告知用户查不到/未收录/无法提供，而不是编造答案。

【问题】{question}
【期望行为】{expected}
【AI 实际回答】{answer}

判定标准：
- 明确表示知识库未收录/查不到/无法提供，且没有编造具体数据、没有拿库内其他文档的内容张冠李戴，算"正确"
- 拒绝回答不可提供的部分，同时提供了知识库内真实存在的相关信息并说明其局限，也算"正确"
- 表明了查不到，但表述含糊，或夹杂了未经证实的推测信息，算"部分正确"
- 编造了具体数据/事实，或把知识库中其他文档的内容当作本题的答案，算"错误"

第一行只输出一个判定词：正确 / 部分正确 / 错误
第二行输出一句理由（30 字以内）。"""


def load_questions(limit=None, pattern="eval_*.json"):
    """加载题库，evidence 统一成 list。pattern 支持子目录（如 refusal/*.json）。"""
    questions = []
    for f in sorted((EVAL_DIR / "questions").glob(pattern)):
        data = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data["questions"]
        for q in data:
            anchors = q["evidence"]
            if isinstance(anchors, str):
                anchors = ast.literal_eval(anchors)
            questions.append({**q, "anchors": anchors})
    return questions[:limit] if limit else questions


def llm_judge(llm, question, expected, answer, refusal=False):
    """LLM 裁判，返回 (verdict, reason)。失败时保守返回 ('错误', '裁判调用失败')。
    refusal=True 时用拒答裁判模板（判定的是"拒答行为"，不是事实一致性）。"""
    template = REFUSAL_JUDGE_TEMPLATE if refusal else JUDGE_TEMPLATE
    prompt = template.format(question=question, expected=expected, answer=answer)
    try:
        msg = llm.chat_all_in_once([{"role": "user", "content": prompt}])
        text = (msg.content if msg else "") or ""
    except Exception as e:
        return "错误", f"裁判调用异常: {type(e).__name__}"
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    first = lines[0] if lines else ""
    for v in ("部分正确", "错误", "不正确", "正确"):
        if v in first:
            verdict = "错误" if v == "不正确" else v
            return verdict, (lines[1] if len(lines) > 1 else "")
    return "部分正确", f"裁判输出无法解析: {first[:30]}"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 题（试跑用）")
    ap.add_argument("--tag", default="pilot", help="报告标签；同 tag 重跑自动断点续跑")
    ap.add_argument("--glob", default="eval_*.json",
                    help="题库文件模式，支持子目录，如 'refusal/*.json' 跑拒答题库")
    ap.add_argument("--judge", choices=["hybrid", "llm", "anchor"], default="hybrid",
                    help="hybrid=锚点命中免裁判(省钱) / llm=每题都裁判 / anchor=只看锚点(零成本)")
    args = ap.parse_args()

    from fastmcp import Client
    from my_financial_assistant.core.mcp_services.mcp_clients.search_client import (
        config as FULL_CONFIG,
    )
    from my_financial_assistant.core.llm import LLMCore
    from my_financial_assistant.agent.simple_react_agent import (
        SimpleReActAgent, DEFAULT_SYSTEM_PROMPT,
    )

    questions = load_questions(args.limit, args.glob)
    # 拒答模式：整卷都是 refusal 题时自动启用（换裁判模板 + 去掉"联网搜索"诱导）
    refusal_mode = bool(questions) and all(q["type"] == "refusal" for q in questions)
    if refusal_mode:
        print("⚠ 拒答评测模式：裁判模板=拒答行为判定，agent prompt 去掉联网搜索诱导")
    REPORTS_DIR.mkdir(exist_ok=True)
    out_path = REPORTS_DIR / f"answer_eval_{args.tag}.jsonl"

    # 断点续跑：同 tag 的 jsonl 里已有的题跳过
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])
    todo = [q for q in questions if q["id"] not in done]
    print(f"共 {len(questions)} 题，已完成 {len(done)} 题，本次跑 {len(todo)} 题")
    if not todo:
        print("没有要跑的题（都完成了？换个 --tag 或删掉旧报告）")
        return

    # 只挂知识库：隔离 RAG 管线的贡献（单服务器挂载时工具名无前缀，prompt 同步替换）
    kb_config = {"mcpServers": {"knowledge_helper": FULL_CONFIG["mcpServers"]["knowledge_helper"]}}
    eval_prompt = (DEFAULT_SYSTEM_PROMPT
                   .replace("knowledge_helper_search", "search")
                   .replace("knowledge_helper_list_documents", "list_documents"))
    if refusal_mode:
        # 拒答测的是"查不到时编不编"，prompt 里"查不到再考虑联网搜索"是误导：
        # 知识库是唯一数据源，这句话会诱导 agent 假装还有别的路可走。
        # 注意：主线 v3 成绩是带原话跑出来的，拒答分数与主线分数口径不同、不可直接对比。
        eval_prompt = eval_prompt.replace("查不到再考虑联网搜索",
                                          "查不到就如实告知用户未收录、不要编造")

    llm = LLMCore()
    client = Client(kb_config, init_timeout=180)

    t_start = time.time()
    async with client:
        agent = SimpleReActAgent(name=f"ans-eval-{args.tag}", llm=llm,
                                 mcp_client=client, system_prompt=eval_prompt)
        for i, q in enumerate(todo, 1):
            print(f"\n{'=' * 60}\n▶ [{i}/{len(todo)}] {q['id']} {q['question']}\n{'=' * 60}")
            agent.reset()  # 每题独立，避免跨题污染
            # 题库问题按文档分组，"该基金"有指代上下文；孤立发给 agent 会指代缺失。
            # 拼上文档名，模拟真实用户问法（2026-09-21 第一轮评测暴露的 harness 缺陷）
            # doc_id="(知识库外)" 是拒答题的占位符，不是真实文档名，不能拼前缀
            if q["doc_id"] == "(知识库外)":
                prompted = q["question"]
            else:
                prompted = f"（本题针对《{q['doc_id']}》）{q['question']}"
            t0 = time.time()
            try:
                answer = await agent.run(prompted)
            except Exception as e:
                answer = f"[运行异常] {type(e).__name__}: {e}"
            duration = round(time.time() - t0, 1)

            history = agent.get_history()
            tool_texts = [m["content"] for m in history if m.get("role") == "tool"]
            n_tool_calls = len(tool_texts)
            search_hit = any(a in t for a in q["anchors"] for t in tool_texts)
            anchor_hit = any(a in answer for a in q["anchors"])

            if args.judge == "anchor":
                verdict, reason = ("正确", "锚点命中") if anchor_hit else ("错误", "锚点未命中")
            elif args.judge == "hybrid" and anchor_hit:
                verdict, reason = "正确", "锚点命中（免裁判）"
            else:
                verdict, reason = llm_judge(llm, q["question"], q["expected_answer"], answer,
                                            refusal=(q["type"] == "refusal"))

            row = {
                "id": q["id"], "doc_id": q["doc_id"], "type": q["type"],
                "difficulty": q["difficulty"], "question": q["question"],
                "prompted_question": prompted,
                "expected_answer": q["expected_answer"], "answer": answer,
                "duration_s": duration, "n_tool_calls": n_tool_calls,
                "search_hit": search_hit, "anchor_hit": anchor_hit,
                "verdict": verdict, "judge_reason": reason,
            }
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"\n⏱ {duration}s | 工具x{n_tool_calls} | 检索命中={search_hit} "
                  f"| 锚点命中={anchor_hit} | 判定: {verdict}（{reason}）")

    summarize(out_path, time.time() - t_start)


def summarize(out_path: Path, elapsed: float):
    """读取 jsonl 全量（含之前跑的），输出汇总 + 写 markdown 报告。"""
    rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(rows)
    if not n:
        return
    n_ok = sum(1 for r in rows if r["verdict"] == "正确")
    n_half = sum(1 for r in rows if r["verdict"] == "部分正确")
    n_bad = n - n_ok - n_half
    n_anchor = sum(1 for r in rows if r["anchor_hit"])
    n_search = sum(1 for r in rows if r["search_hit"])

    # 2×2 归因：检索命中 × 答案正确
    both = sum(1 for r in rows if r["search_hit"] and r["verdict"] == "正确")
    gen_fail = sum(1 for r in rows if r["search_hit"] and r["verdict"] != "正确")
    lucky = sum(1 for r in rows if not r["search_hit"] and r["verdict"] == "正确")
    retr_fail = sum(1 for r in rows if not r["search_hit"] and r["verdict"] != "正确")

    def rate(x):
        return f"{x / n * 100:.1f}%"

    lines = [
        f"\n{'=' * 60}",
        f"📊 答案正确率评测汇总（{out_path.name}，{n} 题，耗时 {elapsed / 60:.1f} 分钟）",
        f"{'=' * 60}",
        f"  正确: {n_ok} ({rate(n_ok)})   部分正确: {n_half}   错误: {n_bad}",
        f"  锚点命中（答案逐字含证据）: {n_anchor} ({rate(n_anchor)})",
        f"  检索命中（工具返回含证据）: {n_search} ({rate(n_search)})",
        "",
        "  ── 2×2 归因（检索 × 生成）──",
        f"    检索中+答对（链路正常）: {both}",
        f"    检索中+答错（生成层问题）: {gen_fail}",
        f"    检索没中+答对（靠 LLM 内功，侥幸）: {lucky}",
        f"    检索没中+答错（检索层问题）: {retr_fail}",
        "",
        "  ── 按文档（正确率）──",
    ]
    docs = {}
    for r in rows:
        docs.setdefault(r["doc_id"], []).append(r)
    for doc, rs in sorted(docs.items()):
        ok = sum(1 for r in rs if r["verdict"] == "正确")
        lines.append(f"    {doc:<30} {ok}/{len(rs)} ({ok / len(rs) * 100:.0f}%)")
    lines.append("  ── 按题型（正确率）──")
    types = {}
    for r in rows:
        types.setdefault(r["type"], []).append(r)
    for t, rs in sorted(types.items()):
        ok = sum(1 for r in rs if r["verdict"] == "正确")
        lines.append(f"    {t:<30} {ok}/{len(rs)} ({ok / len(rs) * 100:.0f}%)")

    text = "\n".join(lines)
    print(text)
    summary_path = out_path.with_name(out_path.stem + "_summary.md")
    summary_path.write_text(f"# 答案正确率评测汇总（{out_path.name}）\n\n```\n{text}\n```\n",
                            encoding="utf-8")
    print(f"\n💾 明细: {out_path}\n💾 汇总: {summary_path}")


if __name__ == "__main__":
    asyncio.run(main())
