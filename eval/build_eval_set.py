# -*- coding: utf-8 -*-
"""
build_eval_set.py — 评测集构建脚本（一次性 + 可重复执行）

做四件事：
1. 应用人工核对出的答案修正（gold-025 截断、dcyx-006 边界档位错误）
2. 给每题补 doc_id（按 id 前缀绑定到招募书，与 eval/corpus/ 文件名对齐）
3. 自动为每题生成 evidence：从 expected_answer 中提取在原文里【逐字出现】的
   最长片段（经 NFKC + 去空白归一化后匹配），作为检索命中判定的金标准锚点；
   匹配不到的题目标记 needs_manual_evidence，需人工补锚点
4. 以规范文件名输出 JSON 到 eval/questions/

用法：
    .financial_assistant/Scripts/python.exe eval/build_eval_set.py
"""

import json
import re
import sys
import unicodedata
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "eval" / "corpus"
EVAL_DIR = PROJECT_ROOT / "eval" / "questions"

# id 前缀 → (doc_id, 输出文件名)
DOC_MAP = {
    "etf":  ("A股ETF建信招募书", "eval_etf_jianxin.json"),
    "gold": ("易方达黄金主题LOF招募书", "eval_gold_efunds.json"),
    "dcyx": ("大成优选混合型证券投资基金LOF招募书", "eval_dcyx_youxuan.json"),
    "hsi":  ("大成恒生指数LOF招募书", "eval_hsi_dacheng.json"),
}

# 人工核对后确认的答案修正
ANSWER_FIXES = {
    "gold-025": "容诚会计师事务所（特殊普通合伙）",
    "dcyx-006": (
        "申购50万元适用1.00%，申购200万元适用0.60%"
        "（场外日常申购费率表：M<50万元为1.50%，50万≤M<200万元为1.00%，"
        "200万≤M<500万元为0.60%，M≥500万元为1000元/笔；金额恰好等于档位"
        "下限的落入高一档）"
    ),
}

MIN_EVIDENCE_LEN = 6    # evidence 片段最小长度（归一化后）
MAX_EVIDENCE = 3        # 每题最多锚点数


def normalize(s: str) -> str:
    """NFKC（全半角统一）+ 去所有空白，供逐字匹配用。"""
    s = unicodedata.normalize("NFKC", s)
    return re.sub(r"\s+", "", s)


def longest_verbatim_spans(answer: str, doc_norm: str,
                           min_len: int = MIN_EVIDENCE_LEN) -> list:
    """从答案中找出在归一化原文里逐字出现的最长互不重叠片段。

    思路：对答案归一化串跑滑动窗口，贪心取最长匹配；跳过已覆盖区间。
    """
    ans = normalize(answer)
    spans = []
    used = [False] * len(ans)
    for size in range(len(ans), min_len - 1, -1):
        for i in range(0, len(ans) - size + 1):
            if any(used[i:i + size]):
                continue
            frag = ans[i:i + size]
            if frag in doc_norm:
                spans.append(frag)
                for j in range(i, i + size):
                    used[j] = True
    # 过滤：太短、纯标点/语气词片段没锚点价值
    cleaned = []
    for sp in spans:
        if len(sp) < min_len:
            continue
        if not re.search(r"[一-鿿0-9A-Za-z]", sp):
            continue
        cleaned.append(sp)
    # 按长度降序去重取前 MAX_EVIDENCE 个
    cleaned.sort(key=len, reverse=True)
    out = []
    for sp in cleaned:
        if not any(sp in o or o in sp for o in out):
            out.append(sp)
        if len(out) >= MAX_EVIDENCE:
            break
    return out


def main() -> None:
    # 加载归一化原文
    docs = {}
    for prefix, (doc_id, _) in DOC_MAP.items():
        p = CACHE_DIR / f"{doc_id}.txt"
        if not p.exists():
            raise SystemExit(f"❌ 缺少缓存文本: {p}（先跑 eval/parse_cache.py）")
        docs[prefix] = normalize(p.read_text(encoding="utf-8"))

    src_files = sorted(EVAL_DIR.rglob("*.txt"))   # raw/ 子目录里的手稿也认
    if not src_files:
        raise SystemExit(f"❌ {EVAL_DIR} 下没有源文件")

    total, ok, manual = 0, 0, []
    for src in src_files:
        questions = json.loads(src.read_text(encoding="utf-8"))
        for q in questions:
            prefix = q["id"].split("-")[0]
            if prefix not in DOC_MAP:
                raise SystemExit(f"❌ 未知 id 前缀: {q['id']}")
            q["doc_id"] = DOC_MAP[prefix][0]
            if q["id"] in ANSWER_FIXES:
                q["expected_answer"] = ANSWER_FIXES[q["id"]]
                q["note"] = "答案经原文核对修正"
            ev = longest_verbatim_spans(q["expected_answer"], docs[prefix])
            if not ev:
                # 短答案兜底：整个答案（如人名"张溢麟"）本身就是锚点
                whole = normalize(q["expected_answer"])
                if 2 <= len(whole) < MIN_EVIDENCE_LEN and whole in docs[prefix]:
                    ev = [whole]
            if ev:
                q["evidence"] = ev
                ok += 1
            else:
                q["evidence"] = []
                q["needs_manual_evidence"] = True
                manual.append(q["id"])
            total += 1

        out_path = EVAL_DIR / DOC_MAP[questions[0]["id"].split("-")[0]][1]
        out_path.write_text(
            json.dumps(questions, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"💾 {out_path.name}: {len(questions)} 题")

    print(f"\n共 {total} 题，evidence 自动锚定 {ok} 题")
    if manual:
        print(f"⚠️  需人工补锚点 {len(manual)} 题: {manual}")


if __name__ == "__main__":
    main()
