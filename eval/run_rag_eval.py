# -*- coding: utf-8 -*-
"""
run_rag_eval.py — RAG 检索评测执行器（基线：纯向量检索）

流程：四份缓存语料 → TextSplitter 切块 → BGE 向量化 → Qdrant :memory:
     → 逐题检索 → 按 evidence 锚点自动判命中 → Hit@K / MRR 报告

检索模式（--mode）：
    vector  纯向量检索（基线）
    hybrid  混合检索：BM25 + 向量 → RRF 融合 → bge-reranker 精排
            （复用 my_financial_assistant.core.rag.retriever.HybridRetriever，
             BM25 用纯内存实例，不碰生产 bm25_index.pkl）

全程进程内完成，不需要启动 Qdrant docker；语料用 eval/corpus/
里的缓存文本（与评测集 doc_id 对齐），不重复跑 docling。

用法（在项目根目录运行）：
    .financial_assistant/Scripts/python.exe eval/run_rag_eval.py
    .financial_assistant/Scripts/python.exe eval/run_rag_eval.py --mode hybrid --tag hybrid
    .financial_assistant/Scripts/python.exe eval/run_rag_eval.py --chunk-size 800 --tag cs800

报告同时打印到控制台并写入 eval/reports/eval_<时间戳>_<tag>.json，
同一参数多次运行结果可复现（语料、切块、模型全部固定）。
"""

import argparse
import json
import logging
import os
import re
import sys
import unicodedata
import uuid
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Optional

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

# 模型已本地缓存，跳过联网检查（模型不全时去掉本行即可自动下载）
os.environ.setdefault("HF_HUB_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
CACHE_DIR = PROJECT_ROOT / "eval" / "corpus"
EVAL_DIR = PROJECT_ROOT / "eval" / "questions"
RESULTS_DIR = PROJECT_ROOT / "eval" / "reports"

logger = logging.getLogger(__name__)

_QDRANT_NS = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def normalize(s: str) -> str:
    """与 build_eval_set.py 口径一致：NFKC + 去空白。"""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s))


def load_questions(pattern: str = "eval_*.json") -> list:
    files = sorted(EVAL_DIR.glob(pattern))
    if not files:
        raise SystemExit(f"❌ {EVAL_DIR} 下没有 {pattern}，先跑 eval/build_eval_set.py")
    questions = []
    for f in files:
        questions.extend(json.loads(f.read_text(encoding="utf-8")))
    return questions


def build_index(questions: list, chunk_size: int, chunk_overlap: int,
                min_chunk_size: int, full_corpus: bool = False):
    """切分全部语料并写入内存向量库。

    返回 (vector_store, embedding, 块统计, config, doc_chunks)。
    config 需原样传给 HybridRetriever 才能复用同一个 :memory: 向量库单例；
    doc_chunks 供 BM25 建索引（同一批块，保证两条召回通道语料一致）。
    """
    from my_financial_assistant.core.rag.config import RAGConfig
    from my_financial_assistant.core.rag.splitter import TextSplitter
    from my_financial_assistant.core.rag.embedding import get_embedding_model
    from my_financial_assistant.core.rag.vector_store import get_vector_store
    from qdrant_client.models import PointStruct

    config = RAGConfig()
    config.qdrant_url = ":memory:"
    config.collection_name = f"eval_{datetime.now():%H%M%S}"
    config.chunk_size, config.chunk_overlap = chunk_size, chunk_overlap
    config.min_chunk_size = min_chunk_size

    splitter = TextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                            min_chunk_size=min_chunk_size)
    embedding = get_embedding_model(config)
    config.vector_dim = embedding.dim
    store = get_vector_store(config)

    # 默认只索引题目涉及的文档（历史可比口径）；
    # --full-corpus 时索引 corpus/ 下全部文档（holdout 口径：跨库干扰与生产一致）
    if full_corpus:
        doc_ids = sorted(p.stem for p in CACHE_DIR.glob("*.txt"))
    else:
        doc_ids = sorted({q["doc_id"] for q in questions})
    stats, doc_chunks = {}, {}
    for doc_id in doc_ids:
        p = CACHE_DIR / f"{doc_id}.txt"
        if not p.exists():
            raise SystemExit(f"❌ 缺少语料缓存: {p}（先跑 eval/parse_cache.py）")
        text = p.read_text(encoding="utf-8")
        chunks = splitter.split(text, doc_id=doc_id)
        stats[doc_id] = len(chunks)
        doc_chunks[doc_id] = chunks

        vectors = embedding.encode_batch([c.content for c in chunks])
        points = [
            PointStruct(
                id=str(uuid.uuid5(_QDRANT_NS, f"{doc_id}#{i}")),
                vector=vec.tolist(),
                payload={
                    "doc_id": doc_id,
                    "chunk_id": f"{doc_id}#{i}",
                    "text": c.content,
                    "doc_type": "prospectus",
                },
            )
            for i, (c, vec) in enumerate(zip(chunks, vectors))
        ]
        store.upsert(points)
        logger.info(f"📥 {doc_id}: {len(chunks)} 块已入库")

    return store, embedding, stats, config, doc_chunks


def build_search_fn(mode: str, store, embedding, config, doc_chunks,
                    rerank_max_length: int = 256):
    """按模式构造统一的检索函数 search_fn(query, k, doc_id=None) -> List[Dict]。

    doc_id 不为 None 时按文档过滤（--doc-filter 实验：模拟 agent 已知
    目标文档的生产场景，Qdrant/BM25 两侧都是原生过滤）。
    rerank_max_length：reranker 输入截断长度，256 是 CPU 时代的提速妥协，
    生产默认 512（--rerank-max-length 可对齐）。
    """
    if mode == "vector":
        def vector_search(query: str, k: int, doc_id: str = None):
            qvec = embedding.encode([query])[0].tolist()
            return store.search(query_vector=qvec, limit=k, doc_id=doc_id)
        return vector_search

    if mode == "hybrid":
        from my_financial_assistant.core.rag.bm25_store import get_bm25_store
        from my_financial_assistant.core.rag.retriever import HybridRetriever
        from my_financial_assistant.core.rag.reranker import Reranker

        # 评测用纯内存 BM25，不碰生产 bm25_index.pkl
        config.bm25_index_path = None
        bm25 = get_bm25_store(index_path=None)
        # Chunk 自带 doc_id/chunk_id/metadata（与向量点 payload 同格式），直接喂
        all_chunks = [c for chunks in doc_chunks.values() for c in chunks]
        bm25.index(all_chunks)
        logger.info(f"📥 BM25 索引完成: {len(all_chunks)} 块")

        reranker = Reranker(model_name=config.reranker_model,
                            device=config.reranker_device)
        # 与 HybridRetriever 同一条链路（BM25+向量→RRF→Reranker），
        # 仅两处为 CPU 评测提速的偏差，对排序质量影响很小：
        #   1. 候选封顶取 search_top_k(20)，与生产 final_top_k=5 时的
        #      候选量一致（生产 top_k=10 时才会放大到 40）；
        #   2. rerank max_length 默认 256（生产 512），可用
        #      --rerank-max-length 512 对齐生产口径。
        cand_cap = config.search_top_k

        def hybrid_search(query: str, k: int, doc_id: str = None):
            qvec = embedding.encode([query])[0].tolist()
            vres = store.search(query_vector=qvec, limit=config.search_top_k,
                                doc_id=doc_id)
            bres = bm25.search(query, limit=config.search_top_k, doc_id=doc_id)
            fused = HybridRetriever._rrf_fuse(vres, bres)
            seen, cands = set(), []
            for r in fused:
                if r["chunk_id"] in seen:
                    continue
                seen.add(r["chunk_id"])
                cands.append(r)
            cands = cands[:cand_cap]
            if not cands:
                return []
            reranked = reranker.rerank(query, [c["text"] for c in cands],
                                       top_k=k, max_length=rerank_max_length)
            out = []
            for item in reranked:
                r = cands[item["index"]]
                r["rerank_score"] = item["score"]
                out.append(r)
            out.sort(key=lambda x: x["rerank_score"], reverse=True)
            return out[:k]

        return hybrid_search

    raise SystemExit(f"❌ 未知检索模式: {mode}")


def evaluate(search_fn, questions: list, ks: list,
             progress_path: Optional[Path] = None,
             doc_filter: bool = False) -> dict:
    """逐题检索并判定命中，返回指标与逐题明细。

    断点续跑：progress_path 存在时先加载已完成题目，逐题追加写入；
    reranker 在 CPU 上较慢（hybrid 全程约 8 分钟），中途被杀可原地续跑。
    doc_filter=True 时把题目所属 doc_id 传给检索函数（跨库撞车实验）。
    """
    max_k = max(ks)
    details: list = []
    done_ids = set()
    if progress_path and progress_path.exists():
        for line in progress_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                details.append(d)
                done_ids.add(d["id"])
        if done_ids:
            print(f"  ⏩ 断点续跑：已完成 {len(done_ids)} 题，继续剩余部分")

    fp = open(progress_path, "a", encoding="utf-8") if progress_path else None
    t_start = datetime.now()
    try:
        for n, q in enumerate(questions, 1):
            if q["id"] in done_ids:
                continue
            tq = datetime.now()
            hits = search_fn(q["question"], max_k,
                             doc_id=q["doc_id"] if doc_filter else None)

            first_rank, hit_doc_ok = None, False
            for rank, h in enumerate(hits, 1):
                text_norm = normalize(h["text"])
                if any(normalize(ev) in text_norm for ev in q["evidence"]):
                    first_rank = rank
                    hit_doc_ok = (h["doc_id"] == q["doc_id"])
                    break

            details.append({
                "id": q["id"], "doc_id": q["doc_id"], "type": q["type"],
                "difficulty": q["difficulty"], "question": q["question"],
                "first_hit_rank": first_rank,      # None = 未命中
                "hit_in_correct_doc": hit_doc_ok,
                "top1_chunk_id": hits[0]["chunk_id"] if hits else None,
            })
            if fp:
                fp.write(json.dumps(details[-1], ensure_ascii=False) + "\n")
                fp.flush()
            if n % 10 == 0 or n == 1:
                dt = (datetime.now() - tq).seconds
                total = (datetime.now() - t_start).seconds
                print(f"  … 进度 {n}/{len(questions)} 本题{dt}s 累计{total}s",
                      flush=True)
    finally:
        if fp:
            fp.close()

    def hit_rate(k, subset):
        if not subset:
            return None, 0
        n = sum(1 for d in subset
                if d["first_hit_rank"] is not None and d["first_hit_rank"] <= k)
        return n / len(subset), n

    metrics = {"n_questions": len(details)}
    for k in ks:
        rate, n = hit_rate(k, details)
        metrics[f"hit@{k}"] = round(rate, 4)
        metrics[f"hit@{k}_count"] = f"{n}/{len(details)}"
    mrr = sum(1.0 / d["first_hit_rank"] for d in details
              if d["first_hit_rank"]) / len(details)
    metrics["mrr"] = round(mrr, 4)
    # 命中且来自正确文档的比例（锚点撞库检测）
    correct = sum(1 for d in details
                  if d["first_hit_rank"] and d["hit_in_correct_doc"])
    hits_total = sum(1 for d in details if d["first_hit_rank"])
    metrics["hit_in_correct_doc"] = f"{correct}/{hits_total}"

    # 分维度拆解（按主 K = 5 或最大 K 中较小者）
    main_k = 5 if 5 in ks else max(ks)
    breakdown = {"by_doc": {}, "by_type": {}, "by_difficulty": {}}
    for d in details:
        for key, val in (("by_doc", d["doc_id"]), ("by_type", d["type"]),
                         ("by_difficulty", d["difficulty"])):
            breakdown[key].setdefault(val, []).append(d)
    for key in breakdown:
        for val, subset in sorted(breakdown[key].items()):
            rate, n = hit_rate(main_k, subset)
            breakdown[key][val] = {"n": len(subset),
                                   f"hit@{main_k}": round(rate, 4),
                                   "hit_count": n}

    missed = [d for d in details if d["first_hit_rank"] is None]
    return {"metrics": metrics, "breakdown": breakdown,
            "missed": missed, "details": details}


def print_report(report: dict, ks: list, tag: str, chunk_stats: dict,
                 chunk_size: int, chunk_overlap: int) -> None:
    m = report["metrics"]
    print(f"\n{'=' * 64}")
    print(f"📊 RAG 检索评测报告  [{tag}]")
    print(f"{'=' * 64}")
    print(f"  切块: size={chunk_size} overlap={chunk_overlap}  "
          f"总块数={sum(chunk_stats.values())}  题库={m['n_questions']} 题")
    line = "  ".join(f"Hit@{k}={m[f'hit@{k}']:.1%}({m[f'hit@{k}_count']})"
                     for k in ks)
    print(f"  {line}")
    print(f"  MRR={m['mrr']:.4f}   命中且属正确文档: {m['hit_in_correct_doc']}")

    main_k = 5 if 5 in ks else max(ks)
    for key, label in (("by_doc", "按文档"), ("by_type", "按题型"),
                       ("by_difficulty", "按难度")):
        print(f"\n  ── {label}（Hit@{main_k}）──")
        for val, r in report["breakdown"][key].items():
            print(f"    {val:<28} {r[f'hit@{main_k}']:>6.1%}  "
                  f"({r['hit_count']}/{r['n']})")

    if report["missed"]:
        print(f"\n  ── 未命中题（{len(report['missed'])} 题，top{max(ks)} 内无锚点）──")
        for d in report["missed"]:
            print(f"    ❌ {d['id']} [{d['type']}/{d['difficulty']}] "
                  f"{d['question'][:40]}")
    else:
        print(f"\n  🎉 全部题目在 top{max(ks)} 内命中")
    print(f"{'=' * 64}\n")


def main():
    ap = argparse.ArgumentParser(description="RAG 检索评测执行器")
    ap.add_argument("--mode", choices=["vector", "hybrid"], default="vector",
                    help="vector=纯向量基线；hybrid=BM25+RRF+Reranker 混合检索")
    ap.add_argument("--chunk-size", type=int, default=None,
                    help="切块大小（不传则读 RAGConfig.chunk_size，与生产口径一致）")
    ap.add_argument("--chunk-overlap", type=int, default=120)
    ap.add_argument("--min-chunk-size", type=int, default=50)
    ap.add_argument("--ks", default="1,3,5,10", help="Hit@K 的 K 值，逗号分隔")
    ap.add_argument("--tag", default="", help="本次运行的标签（写入报告文件名）")
    ap.add_argument("--doc-filter", action="store_true",
                    help="按题目所属文档过滤检索（模拟 agent 已知目标文档的场景，"
                         "用于跨库撞车实验；注意这是 oracle 上限口径）")
    ap.add_argument("--rerank-max-length", type=int, default=256,
                    help="reranker 输入截断长度（默认 256=评测提速口径；"
                         "512=生产口径，GPU 下建议对齐）")
    ap.add_argument("--no-save", action="store_true", help="不落盘报告")
    ap.add_argument("--glob", default="eval_*.json",
                    help="题库文件模式（支持子目录，如 'holdout/eval_*.json' 跑 holdout 卷）")
    ap.add_argument("--full-corpus", action="store_true",
                    help="索引 eval/corpus/ 下全部文档（holdout 口径：跨库干扰与生产一致）；"
                         "默认只索引题目涉及的文档（历史可比口径）")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s:%(name)s:%(message)s")

    ks = sorted({int(k) for k in args.ks.split(",")})
    if args.chunk_size is None:
        from my_financial_assistant.core.rag.config import RAGConfig
        args.chunk_size = RAGConfig().chunk_size   # 与生产口径同源
    tag = args.tag or f"{args.mode}_cs{args.chunk_size}"

    questions = load_questions(args.glob)
    print(f"📚 题库加载: {len(questions)} 题  模式: {args.mode}", flush=True)

    t0 = datetime.now()
    store, embedding, chunk_stats, config, doc_chunks = build_index(
        questions, args.chunk_size, args.chunk_overlap, args.min_chunk_size,
        full_corpus=args.full_corpus)
    print(f"🗄️ 向量库入库完成: {sum(chunk_stats.values())} 块 "
          f"(耗时 {(datetime.now()-t0).seconds}s)", flush=True)

    t0 = datetime.now()
    search_fn = build_search_fn(args.mode, store, embedding, config, doc_chunks,
                                rerank_max_length=args.rerank_max_length)
    print(f"🔧 检索器就绪 (耗时 {(datetime.now()-t0).seconds}s)", flush=True)

    RESULTS_DIR.mkdir(exist_ok=True)
    progress_path = RESULTS_DIR / f".progress_{tag}.jsonl"
    report = evaluate(search_fn, questions, ks, progress_path=progress_path,
                      doc_filter=args.doc_filter)
    if progress_path.exists():
        progress_path.unlink()          # 跑完即清，留下次干净起点
    print_report(report, ks, tag, chunk_stats, args.chunk_size,
                 args.chunk_overlap)

    if not args.no_save:
        RESULTS_DIR.mkdir(exist_ok=True)
        out = RESULTS_DIR / f"eval_{datetime.now():%Y%m%d_%H%M%S}_{tag}.json"
        out.write_text(json.dumps(
            {"tag": tag,
             "config": {"chunk_size": args.chunk_size,
                        "chunk_overlap": args.chunk_overlap,
                        "min_chunk_size": args.min_chunk_size,
                        "retriever": args.mode,
                        "doc_filter": args.doc_filter,
                        "rerank_max_length": args.rerank_max_length,
                        "ks": ks},
             "chunk_stats": chunk_stats, **report},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"💾 报告已保存: {out}")


if __name__ == "__main__":
    main()
