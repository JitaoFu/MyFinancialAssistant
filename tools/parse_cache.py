# -*- coding: utf-8 -*-
"""
parse_cache.py — 开发调试工具（非入库依赖，RAG pipeline 不经过本脚本）。

解析 PDF 并缓存清洗后的文本到 data/parsed_cache/，供切块调试/评测反复使用，
避免每次迭代都重跑 docling（每份招募书约 2 分钟）。缓存文本同时作为
评测体系的标准语料：出题、标注金标准、入库都用同一份文本，结果才可复现。

用法（在项目根目录运行）：
    .financial_assistant/Scripts/python.exe tools/parse_cache.py "A股ETF建信招募书.PDF"
    .financial_assistant/Scripts/python.exe tools/parse_cache.py 文件1.PDF 文件2.PDF

缓存位置：data/parsed_cache/<文件名>.txt（已做 join_broken_paragraphs + collapse_cjk_spaces，
与 inspect_chunks.py / 入库 pipeline 口径一致）。已存在的缓存直接跳过，--force 可重解析。
"""

import argparse
import logging
import sys
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # tools/ 的上一级
CACHE_DIR = PROJECT_ROOT / "data" / "parsed_cache"
sys.path.insert(0, str(PROJECT_ROOT))


def parse_and_cache(pdf_path: Path, force: bool = False) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / f"{pdf_path.stem}.txt"
    if out.exists() and not force:
        logging.info(f"⏭️  缓存已存在，跳过: {out.name}")
        return out

    from my_financial_assistant.core.rag.parser import DocumentParser
    from my_financial_assistant.core.rag.cleaner import (
        join_broken_paragraphs, collapse_cjk_spaces,
    )

    parser = DocumentParser()
    parsed = parser.parse(file_path=str(pdf_path), doc_type="prospectus")
    text = join_broken_paragraphs(parsed.content)
    text = collapse_cjk_spaces(text)
    out.write_text(text, encoding="utf-8")
    logging.info(f"💾 缓存完成: {out.name}  文本长度={len(text):,}")
    return out


def main():
    ap = argparse.ArgumentParser(description="解析 PDF 并缓存清洗后文本")
    ap.add_argument("inputs", nargs="+", help="PDF 文件路径（可多个）")
    ap.add_argument("--force", action="store_true", help="忽略已有缓存重新解析")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s:%(name)s:%(message)s")
    for raw in args.inputs:
        p = Path(raw)
        if not p.exists():
            logging.error(f"❌ 文件不存在: {raw}")
            continue
        parse_and_cache(p, force=args.force)


if __name__ == "__main__":
    main()
