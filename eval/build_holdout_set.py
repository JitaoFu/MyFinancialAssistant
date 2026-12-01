# -*- coding: utf-8 -*-
"""
build_holdout_set.py — holdout 评测集构建（南方达元债券招募说明书，25 题）

与 build_eval_set.py 的关系：复用同一套归一化与逐字锚点抽取逻辑，
但 holdout 集独立构建、独立存放（eval/questions/holdout/），
保证"调参用 100 题、验收用 holdout 25 题"的隔离不被意外打破：
holdout 题目不参与任何参数扫描与优化实验，只在最终验收时跑一次。

用法（项目根目录）：
    .financial_assistant/Scripts/python.exe eval/build_holdout_set.py
"""
import json
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

from build_eval_set import normalize, longest_verbatim_spans, MIN_EVIDENCE_LEN

DOC_ID = "南方达元债券招募说明书"
DRAFT = EVAL_DIR / "questions" / "raw" / "nfdy_draft.json"
OUT = EVAL_DIR / "questions" / "holdout" / "eval_nfdy_dayuan.json"
CORPUS = EVAL_DIR / "corpus" / f"{DOC_ID}.txt"


def main() -> None:
    if not CORPUS.exists():
        raise SystemExit(f"❌ 缺少语料缓存: {CORPUS}（先跑 eval/parse_cache.py）")
    doc_norm = normalize(CORPUS.read_text(encoding="utf-8"))

    questions = json.loads(DRAFT.read_text(encoding="utf-8"))
    bad = []
    for q in questions:
        q["doc_id"] = DOC_ID
        ev = longest_verbatim_spans(q["expected_answer"], doc_norm)
        if not ev:
            # 短答案兜底：整个答案（如机构名）本身就是锚点
            whole = normalize(q["expected_answer"])
            if 2 <= len(whole) < MIN_EVIDENCE_LEN and whole in doc_norm:
                ev = [whole]
        if ev:
            q["evidence"] = ev
        else:
            q["evidence"] = []
            bad.append(q["id"])

    if bad:
        raise SystemExit(f"❌ 以下题目锚点抽取失败，需按原文修正答案措辞: {bad}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(questions, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"💾 {OUT.relative_to(EVAL_DIR.parent)}: {len(questions)} 题，evidence 全部锚定成功")


if __name__ == "__main__":
    main()
