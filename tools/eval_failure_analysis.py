# -*- coding: utf-8 -*-
"""
eval_failure_analysis.py — 评测未命中题的失败归因

对最新（或指定）评测报告中 first_hit_rank 为空的题目逐题解剖：
- 金标准锚点落在哪个/哪些块（块 id、长度、内容预览）
- 金标准块在【全量相似度排序】中的真实名次（不止看 top10）
- 检索返回的 top5 实际是什么（来自哪份文档）
- 自动归类：
    A. 召回擦边（gold 名次 11~20）   → 混合检索/rerank 可救
    B. 语义不匹配（gold 名次 >20）   → embedding/查询改写问题
    C. 信息分散（锚点不在同一个块）  → 切块粒度过细或跨段事实
    D. 跨库撞车（top 结果来自错误文档且分数更高）

用法：
    .financial_assistant/Scripts/python.exe tools/eval_failure_analysis.py
    .financial_assistant/Scripts/python.exe tools/eval_failure_analysis.py --report eval_results/eval_xxx.json
"""

import argparse
import json
import logging
import os
import re
import sys
import unicodedata
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

os.environ.setdefault("HF_HUB_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))
RESULTS_DIR = PROJECT_ROOT / "eval_results"

import run_rag_eval as ev  # noqa: E402  复用加载/建库/归一化

logger = logging.getLogger(__name__)


def classify(gold_rank, best_chunk_full_cover, top_wrong_doc):
    """按检索视角归类：命中只需任一锚点，所以核心是金块名次。

    best_chunk_full_cover: 最佳金块是否覆盖全部锚点（False 仅作附注，
    影响的是生成阶段需要多块拼接，不影响检索命中判定）。
    """
    if gold_rank is None:
        return "?. 锚点未出现在任何块（语料/锚点问题）"
    if gold_rank <= 10:
        return "?. 名次≤10 却未命中（判分逻辑需复查）"
    if gold_rank <= 20:
        return "A. 召回擦边（11~20 名，rerank/BM25 可救）"
    if top_wrong_doc:
        return "D. 语义不匹配 + 跨库撞车（>20 名）"
    return "B. 语义不匹配（>20 名）"


def main():
    ap = argparse.ArgumentParser(description="评测未命中题失败归因")
    ap.add_argument("--report", default="", help="评测报告路径（默认取最新）")
    ap.add_argument("--chunk-size", type=int, default=600)
    ap.add_argument("--chunk-overlap", type=int, default=120)
    ap.add_argument("--min-chunk-size", type=int, default=50)
    ap.add_argument("--preview", type=int, default=70, help="预览字符数")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s:%(name)s:%(message)s")

    if args.report:
        report_path = Path(args.report)
    else:
        reports = sorted(RESULTS_DIR.glob("eval_*.json"),
                         key=lambda p: p.stat().st_mtime)
        if not reports:
            raise SystemExit("❌ eval_results/ 为空，先跑 tools/run_rag_eval.py")
        report_path = reports[-1]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    print(f"📄 分析报告: {report_path.name}")

    missed_ids = {d["id"] for d in report["missed"]}
    if not missed_ids:
        print("🎉 该报告没有未命中题")
        return

    questions = [q for q in ev.load_questions() if q["id"] in missed_ids]

    # 用与评测一致的参数重建索引，并保留 chunk 明细
    from my_financial_assistant.core.rag.splitter import TextSplitter
    store, embedding, *_ = ev.build_index(
        questions + [q for q in ev.load_questions() if q["id"] not in missed_ids],
        args.chunk_size, args.chunk_overlap, args.min_chunk_size)

    # 重建每份文档的 chunk 列表（与入库顺序一致 → chunk_id 可对应）
    splitter = TextSplitter(chunk_size=args.chunk_size,
                            chunk_overlap=args.chunk_overlap,
                            min_chunk_size=args.min_chunk_size)
    doc_chunks = {}
    for doc_id in sorted({q["doc_id"] for q in ev.load_questions()}):
        text = (ev.CACHE_DIR / f"{doc_id}.txt").read_text(encoding="utf-8")
        doc_chunks[doc_id] = splitter.split(text, doc_id=doc_id)

    all_payloads = list(store.iter_payloads())
    print(f"🗄️ 库内共 {len(all_payloads)} 块，开始逐题解剖 {len(questions)} 题\n")

    category_count = {}
    for q in questions:
        evid_norm = [ev.normalize(e) for e in q["evidence"]]

        # 1. 金标准块定位：目标文档内含任一锚点的块
        gold_chunks = []
        for i, c in enumerate(doc_chunks[q["doc_id"]]):
            cn = ev.normalize(c.content)
            matched = [e for e in evid_norm if e in cn]
            if matched:
                gold_chunks.append((i, len(c.content), matched, c.content))

        # 最佳金块 = 覆盖锚点最多的块（命中只需任一锚点，
        # 名次也应按「至少含一个锚点的块」计算，与评测口径一致）
        best_full_cover = any(len(matched) == len(evid_norm)
                              for _, _, matched, _ in gold_chunks)

        # 2. 全量相似度排序求 gold 真实名次
        qvec = embedding.encode([q["question"]])[0].tolist()
        full_ranking = store.search(query_vector=qvec, limit=len(all_payloads))
        gold_ids = {f"{q['doc_id']}#{i}" for i, *_ in gold_chunks}
        gold_rank = None
        for rank, h in enumerate(full_ranking, 1):
            if h["chunk_id"] in gold_ids:
                gold_rank = rank
                break

        # 3. top5 实际检索结果
        top5 = store.search(query_vector=qvec, limit=5)
        top_wrong_doc = bool(top5) and top5[0]["doc_id"] != q["doc_id"]

        category = classify(gold_rank, best_full_cover, top_wrong_doc)
        category_count[category] = category_count.get(category, 0) + 1
        if gold_chunks and not best_full_cover:
            category_count.setdefault("（附注）锚点跨块分布", 0)
            category_count["（附注）锚点跨块分布"] += 1

        print(f"{'─' * 64}")
        print(f"❌ {q['id']} [{q['type']}/{q['difficulty']}] {q['question']}")
        print(f"   答案要点: {q['expected_answer'][:args.preview]}")
        print(f"   锚点: {q['evidence']}")
        print(f"   🏷️ 归类: {category}")
        if gold_chunks:
            for i, size, matched, content in gold_chunks:
                prev = re.sub(r"\s+", " ", content)[:args.preview]
                print(f"   🎯 金标准块 {q['doc_id']}#{i} ({size}字, "
                      f"命中锚点{len(matched)}/{len(evid_norm)}): {prev}")
        else:
            print("   🎯 目标文档内没有任何块含锚点！")
        print(f"   📈 金标准块全量名次: {gold_rank if gold_rank else '未上榜'}")
        print("   🔍 top5 实际返回:")
        for rank, h in enumerate(top5, 1):
            prev = re.sub(r"\s+", " ", h["text"])[:args.preview]
            mark = "⚠️ 跨库" if h["doc_id"] != q["doc_id"] else ""
            print(f"      {rank}. [{h['doc_id'][:12]}…] score={h['score']:.3f} "
                  f"{mark} {prev}")

    print(f"\n{'=' * 64}")
    print("📊 失败原因分布:")
    for cat, n in sorted(category_count.items(), key=lambda x: -x[1]):
        print(f"   {cat}: {n} 题")
    print(f"{'=' * 64}\n")


if __name__ == "__main__":
    main()
