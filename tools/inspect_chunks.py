# -*- coding: utf-8 -*-
"""
inspect_chunks.py — RAG 切块质量体检（逐块预览 + 关键指标总览）

用法（在项目根目录运行）：
    python tools/inspect_chunks.py docs/policy.txt
    python tools/inspect_chunks.py docs/report.md --doc-id report_2024
    python tools/inspect_chunks.py docs/whitepaper.pdf --chunk-size 1000
    python tools/inspect_chunks.py docs/policy.txt --full        # 预览时显示完整块内容

特性：
- 逐块预览：直观看到每个块的边界、长度、首行标题和特殊标记
- 指标总览：尺寸分布 + ✅/⚠️/❌ 分级检查项，一眼定位问题
- 表格完整性：检测「表格拦腰截断」（跨块续表未重复表头，🔴），
  大表按行续接且表头已重复的计为预期行为（🟢）
- 只读体检：全程内存操作，不生成中间文件，不写入数据库/向量库
- 「标题重复钉回」只报真正的重复（同一标题文本出现 ≥2 次），
  孤儿标题前移合并产生的「本段标题 + 孤儿标题」属预期行为，计入信息项
"""

import argparse
import importlib.util
import logging
import re
import sys
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
from statistics import median
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # tools/ 的上一级
RAG_DIR = PROJECT_ROOT / "my_financial_assistant" / "core" / "rag"

# ──────────────────────────── 健壮的模块加载 ────────────────────────────
# 包级 __init__ 可能依赖 qdrant_client 等重量级库，体检脚本不应被它们卡住，
# 因此导入失败时回退为「按文件路径直接加载」。

def _load_by_path(mod_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def _import_rag(attr: str, filename: str, fallback: Optional[Callable] = None):
    """优先走包导入，失败则按文件路径加载 my_financial_assistant/core/rag/<filename>"""
    try:
        mod = __import__(f"my_financial_assistant.core.rag.{filename[:-3]}", fromlist=[attr])
        return getattr(mod, attr)
    except Exception:
        path = RAG_DIR / filename
        if not path.exists():
            if fallback is not None:
                return fallback
            raise SystemExit(f"❌ 找不到 {path}，请在项目根目录运行本脚本")
        try:
            return getattr(_load_by_path(f"rag_{filename[:-3]}", path), attr)
        except AttributeError:
            if fallback is not None:
                return fallback
            raise SystemExit(f"❌ {path} 中不存在 {attr}")

TextSplitter = _import_rag("TextSplitter", "splitter.py")
_is_table_line = _import_rag(
    "_is_table_line", "splitter.py",
    fallback=lambda s: str(s).lstrip().startswith("|"))
_TABLE_SEP_RE = re.compile(r"^\|[\s\-:|]+\|?\s*$")  # 与 splitter 口径一致
join_broken_paragraphs = _import_rag(
    "join_broken_paragraphs", "cleaner.py", fallback=lambda t: t)
collapse_cjk_spaces = _import_rag(
    "collapse_cjk_spaces", "cleaner.py", fallback=lambda t: t)

ORPHAN_FLAG_KEYS = ("orphan_heading", "is_orphan_heading", "orphan")

EMPTY_BULLET_RE = re.compile(r"^[-•*]\s*[·•]?\s*$", re.MULTILINE)

def _is_orphan_chunk(chunk) -> bool:
    return any(chunk.meta.get(k) for k in ORPHAN_FLAG_KEYS)

# ──────────────────────────── 文件读取 ────────────────────────────

def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")

def _read_with_docling(path: Path) -> str:
    try:
        DocumentParser = _import_rag("DocumentParser", "parser.py")
    except SystemExit:
        raise SystemExit(
            f"❌ 解析 {path.suffix} 需要 DocumentParser（docling）。\n"
            "   请安装 docling，或先把文件转成 .md / .txt 再体检。"
        )
    parser = DocumentParser()  # 如有本地模型路径可传入 model_path=...
    parsed = parser.parse(file_path=str(path), doc_type="inspection")
    logger.info(
        f"📄 文档解析完成: {parsed.title}, 共 {len(parsed.pages)} 页, "
        f"文本长度={len(parsed.content):,}"
    )
    return parsed.content

READERS: Dict[str, Callable[[Path], str]] = {
    ".txt": _read_text,
    ".md": _read_text,
    ".markdown": _read_text,
}

def load_raw_document(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"❌ 文件不存在: {path}")
    reader = READERS.get(p.suffix.lower(), _read_with_docling)
    text = reader(p)
    # 与入库 pipeline 口径一致：拼段 + 压缩 CJK 空格
    text = join_broken_paragraphs(text)
    text = collapse_cjk_spaces(text)
    return text

# ──────────────────────────── 工具函数 ────────────────────────────

def _longest_common(a: str, b: str) -> str:
    """a 尾部与 b 头部的最长公共子串（O(n²)，体检用足够）"""
    best = ""
    for i in range(1, min(len(a), len(b)) + 1):
        if a[-i:] == b[:i]:
            best = a[-i:]
    return best

def _headings_in_first_lines(content: str, n: int = 3) -> List[str]:
    lines = content.strip().splitlines()
    return [ln.strip() for ln in lines[:n] if TextSplitter._is_heading(ln.strip())]

def _first_meaningful_line(content: str) -> str:
    for ln in content.strip().splitlines():
        if ln.strip():
            return ln.strip()
    return ""


def _first_content_line(content: str) -> str:
    """块内第一行正文（跳过空行与钉回/合并的标题行）。"""
    for ln in content.strip().splitlines():
        s = ln.strip()
        if not s or TextSplitter._is_heading(s):
            continue
        return s
    return ""


def _last_table_group_header(content: str) -> Optional[str]:
    """若块尾是一个表格组，返回该组的表头行；块尾不是表格则返回 None。"""
    lines = content.splitlines()
    last_tbl = -1
    for j in range(len(lines) - 1, -1, -1):
        if _is_table_line(lines[j]):
            last_tbl = j
            break
        if lines[j].strip():
            return None                      # 块尾是非表内容
    if last_tbl < 0:
        return None
    start = last_tbl
    while start - 1 >= 0 and _is_table_line(lines[start - 1]):
        start -= 1
    return lines[start].strip()


# ──────────────────────────── 体检核心 ────────────────────────────

def inspect(chunks: List, splitter: TextSplitter, doc_id: str = "") -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "doc_id": doc_id,
        "total_chunks": len(chunks),
        "sizes": [],
        # 🔴 严重
        "leaked_tail_headings": [],       # 尾部标题残留（标题被切给前一块）
        "duplicate_heading_pin": [],      # 同一标题文本重复钉回
        "table_split_no_header": [],      # 表格拦腰截断：续表没有重复表头
        # 🟡 警告
        "empty_chunks": [],
        "oversized_chunks": [],
        "undersized_chunks": [],
        "no_heading_chunks": [],          # 块内无任何标题上下文
        "overlap_overflow_pairs": [],     # 相邻块重复超过设计 overlap
        "noisy_bullet_chunks": [],        # 空 bullet 噪声行
        # 🟢 预期/信息
        "orphan_placeholder_blocks": [],  # 文档末尾孤儿标题占位块
        "merged_heading_blocks": [],      # 孤儿前移/层级标题合并块（≥2 个不同标题）
        "table_continuation_ok": [],      # 大表按行续接且表头已重复
    }

    contents = [c.content.strip() for c in chunks]
    report["sizes"] = [len(c) for c in contents]

    for i, c in enumerate(chunks):
        content = contents[i]

        # 空块
        if not content:
            report["empty_chunks"].append(i)
            continue

        # 孤儿标题占位块：跳过其余检查，计入信息项
        if _is_orphan_chunk(c):
            report["orphan_placeholder_blocks"].append(
                {"index": i, "content_preview": content[:80]})
            continue

        lines = content.splitlines()

        # 尾部标题残留
        last_line = lines[-1].strip() if lines else ""
        if last_line and TextSplitter._is_heading(last_line) and content != last_line:
            report["leaked_tail_headings"].append(
                {"index": i, "heading": last_line, "content_preview": content[-120:]})

        # 块首标题：区分「重复钉回」与「孤儿前移合并」
        heads = _headings_in_first_lines(content)
        if len(heads) >= 2:
            if len(set(heads)) < len(heads):
                # 同一标题文本出现多次 → 真正的重复钉回（异常）
                report["duplicate_heading_pin"].append(
                    {"index": i, "headings": heads})
            else:
                # 不同标题并存 → 孤儿前移/层级合并（预期，信息项）
                report["merged_heading_blocks"].append(
                    {"index": i, "headings": heads})

        # 标题上下文
        if not any(TextSplitter._is_heading(ln.strip()) for ln in lines):
            report["no_heading_chunks"].append(
                {"index": i, "content_preview": content[:80]})

        # 尺寸：超长判定用「结构性上限」——目标块长 + 重叠量，
        # 覆盖标题钉回、重叠注入、续表表头带来的合理超出
        structural_cap = splitter.chunk_size + splitter.chunk_overlap
        if len(content) > structural_cap:
            # 预览取块尾：便于定位「为什么切不断」（表格行/长列表等）
            report["oversized_chunks"].append({
                "index": i,
                "length": len(content),
                "content_preview": "…" + content[-60:],
            })
        elif len(content) < 50:
            report["undersized_chunks"].append(
                {"index": i, "length": len(content), "content_preview": content[:80]})

        # 噪声行
        if EMPTY_BULLET_RE.search(content):
            report["noisy_bullet_chunks"].append(i)

    # 相邻块大段重复（超过设计 overlap 才算失控；
    # 比较前去掉下一块的钉回标题，避免标题本身被算作重复）
    for i in range(len(contents) - 1):
        tail = contents[i][-200:]
        head_next = contents[i + 1]
        first_nl = head_next.find("\n")
        if first_nl > 0 and TextSplitter._is_heading(head_next[:first_nl].strip()):
            head_next = head_next[first_nl + 1:]
        common = _longest_common(tail, head_next[:200])
        if len(common) > splitter.chunk_overlap:
            report["overlap_overflow_pairs"].append(
                {"pair": (i, i + 1), "length": len(common),
                 "sample": common[:40]})

    # 表格完整性：上一块以表格行结尾、下一块首行（跳过钉回标题）也是表格行，
    # 说明表格跨块。此时下一块必须重复表头（首表行 == 上块末组表头），
    # 否则就是拦腰截断——LLM/embedding 无法知道这些列是什么。
    for i in range(len(contents) - 1):
        header = _last_table_group_header(contents[i])
        if not header:
            continue
        first_next = _first_content_line(contents[i + 1])
        if not (first_next and _is_table_line(first_next)):
            continue
        if first_next == header:
            report["table_continuation_ok"].append({"pair": (i, i + 1)})
        else:
            report["table_split_no_header"].append(
                {"pair": (i, i + 1), "sample": first_next[:60]})

    return report

# ──────────────────────────── 输出：逐块预览 ────────────────────────────

def print_chunk_preview(chunks: List, full: bool = False, width: int = 60) -> None:
    print(f"\n{'─' * 64}")
    print(f"📦 逐块预览（共 {len(chunks)} 块）{'─' * 44}")
    print(f"{'─' * 64}")
    for i, c in enumerate(chunks):
        content = c.content.strip()
        tags = []
        if _is_orphan_chunk(c):
            tags.append("孤儿占位")
        heads = _headings_in_first_lines(content)
        if len(heads) >= 2:
            tags.append("重复钉回!" if len(set(heads)) < len(heads) else "标题合并")
        tag_str = f" [{', '.join(tags)}]" if tags else ""
        print(f"  [{i:>2}] {len(content):>4}字{tag_str}")
        show_lines = content.splitlines() if full else content.splitlines()[:3]
        for ln in show_lines:
            ln = ln.rstrip()
            print(f"   │ {ln[:width]}{'…' if len(ln) > width else ''}")
        hidden = len(content.splitlines()) - len(show_lines)
        if hidden > 0:
            print(f"   │ …（还有 {hidden} 行，--full 查看全部）")
        print(f"   {'─' * 46}")

# ──────────────────────────── 输出：指标总览 ────────────────────────────

def print_report(report: Dict[str, Any], splitter: TextSplitter) -> None:
    sizes = report["sizes"]
    print(f"\n{'=' * 64}")
    print(f"📋 切块体检报告: {report['doc_id']}")
    print(f"{'=' * 64}")

    # ── 尺寸分布总览 ──
    if sizes:
        print(f"  总块数: {report['total_chunks']}  "
              f"最大: {max(sizes)}  最小: {min(sizes)}  "
              f"平均: {sum(sizes) // len(sizes)}  中位: {int(median(sizes))}")
        print(f"  目标块长: {splitter.chunk_size}  "
              f"重叠: {splitter.chunk_overlap}  "
              f"最小块阈值: {splitter.min_chunk_size}")

    def line(ok: bool, label: str, entries: list, detail: str = "",
             level: str = "🟡") -> bool:
        """打印一行检查结果，返回该项是否异常"""
        if entries:
            print(f"\n  {'❌' if level == '🔴' else '⚠️ '} {label}: {len(entries)}")
            for e in entries[:5]:
                if isinstance(e, dict):
                    idx = e.get("index", e.get("pair", "?"))
                    preview = e.get("content_preview",
                                    e.get("heading", e.get("sample", "")))
                    extra = f" | {e['length']}字" if "length" in e else ""
                    print(f"    - 块[{idx}]{extra}: {preview!r}")
                else:
                    print(f"    - 块[{e}]")
            if len(entries) > 5:
                print(f"    ... 还有 {len(entries) - 5} 条未显示")
            if detail:
                print(f"    💡 {detail}")
            return True
        print(f"  ✅ {label}")
        return False

    print(f"\n{'─' * 64}\n  关键指标\n{'─' * 64}")
    has_critical = False
    has_critical |= line(False, "🔴 尾部标题残留",
                         report["leaked_tail_headings"],
                         "标题被切给了前一块，检查 splitter 分段逻辑", "🔴")
    has_critical |= line(False, "🔴 标题重复钉回（同一标题出现多次）",
                         report["duplicate_heading_pin"],
                         "同一标题文本被重复钉入块首，检查 _chunk_body 去重", "🔴")
    has_critical |= line(False, "🔴 表格拦腰截断（续表无表头）",
                         report["table_split_no_header"],
                         "表格跨块但续表未重复表头，检查 splitter 表格感知逻辑", "🔴")

    line(False, "空块", report["empty_chunks"])
    line(False, f"显著超长块（> {splitter.chunk_size}+{splitter.chunk_overlap} 结构上限）",
         report["oversized_chunks"],
         "超出结构上限说明有切不动的内容（超长表格行/无换行长段），确认是否可接受")
    line(False, "过短碎块（< 50 字）", report["undersized_chunks"],
         "短块语义稀薄，考虑调大 min_chunk_size")
    line(False, "无标题上下文块", report["no_heading_chunks"],
         "缺少章节上下文会稀释 embedding 语义")
    line(False, f"相邻块重复失控（> overlap={splitter.chunk_overlap} 字）",
         report["overlap_overflow_pairs"],
         "重复超过设计重叠量，检查窗口回退逻辑")
    line(False, "空 bullet 噪声行", report["noisy_bullet_chunks"],
         "建议在 cleaner 阶段过滤")

    print(f"\n{'─' * 64}\n  预期行为（信息项）\n{'─' * 64}")
    n_orphan = len(report["orphan_placeholder_blocks"])
    n_merged = len(report["merged_heading_blocks"])
    print(f"  🟢 孤儿标题占位块（文档末尾，信息零丢失）: {n_orphan}")
    for e in report["orphan_placeholder_blocks"][:3]:
        print(f"    - 块[{e['index']}]: {e['content_preview']!r}")
    print(f"  🟢 孤儿前移/层级标题合并块: {n_merged}")
    for e in report["merged_heading_blocks"][:3]:
        print(f"    - 块[{e['index']}]: {e['headings']}")
    n_cont = len(report["table_continuation_ok"])
    print(f"  🟢 大表续接（表头已重复，可独立解读）: {n_cont}")
    for e in report["table_continuation_ok"][:3]:
        print(f"    - 块对 {e['pair']}")

    print(f"\n{'=' * 64}")
    if has_critical:
        print("⛔ 存在关键问题（🔴），请先修复再入库！")
    else:
        print("✅ 所有关键检查通过")
    print(f"{'=' * 64}\n")

# ──────────────────────────── CLI 入口 ────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="RAG 切块质量体检（逐块预览 + 指标总览）")
    ap.add_argument("input", nargs="?",
                    help="原始文档路径（.txt/.md/.pdf/.docx…）")
    ap.add_argument("--input", dest="input_opt", help="同位置参数（兼容旧用法）")
    ap.add_argument("--doc-id", default="", help="文档标识（可选）")
    ap.add_argument("--chunk-size", type=int, default=800, help="切块大小（默认800）")
    ap.add_argument("--chunk-overlap", type=int, default=120, help="块重叠（默认120）")
    ap.add_argument("--min-chunk-size", type=int, default=50, help="最小块阈值（默认50）")
    ap.add_argument("--full", action="store_true", help="预览时显示完整块内容")
    args = ap.parse_args()

    path = args.input or args.input_opt
    if not path:
        ap.print_help()
        sys.exit(1)

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s:%(name)s:%(message)s")

    # 1. 读取并清洗原始文档
    text = load_raw_document(path)
    if not text.strip():
        print("⚠️ 文档内容为空")
        return

    # 2. 临时切分（纯内存，不落盘、不入库）
    doc_id = args.doc_id or Path(path).stem
    splitter = TextSplitter(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        min_chunk_size=args.min_chunk_size,
    )
    chunks = splitter.split(text, doc_id=doc_id)
    logger.info(f"✂️ 临时切分完成: {len(chunks)} 块")

    # 3. 逐块预览 → 指标总览
    print_chunk_preview(chunks, full=args.full)
    report = inspect(chunks, splitter, doc_id=doc_id)
    print_report(report, splitter)


if __name__ == "__main__":
    main()
