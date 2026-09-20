"""切块体检脚本 —— 只读不写，检查切块质量并给出优化建议

用法:
    python inspect_chunks.py <文件路径>     # 体检一个待入库文件（PDF/MD/TXT）
    python inspect_chunks.py --db           # 体检库里已入库的所有文档
"""
import re
import sys
from my_financial_assistant.core.rag.cleaner import (
    clean_document, looks_like_ppt,
    join_broken_paragraphs, collapse_cjk_spaces,
)

# ============================================================
# ⚙️ 项目路径配置 —— 按你的实际结构改这两行 import
# ============================================================
try:
    from my_financial_assistant.core.rag.splitter import TextSplitter
except ImportError:
    print("❌ 找不到 TextSplitter，请修改文件顶部的 import 路径")
    sys.exit(1)

# 解析器：用于模式1（体检本地文件）。如果类名/模块路径不同请改。
# 若不方便 import，也可以只跑 --db 模式，或把 PDF 转成 md/txt 再用模式1。
PARSER_IMPORT = "my_financial_assistant.core.rag.document_process_pipeline"
PARSER_CLASS = "DocumentProcessPipeline"


HEADING_RE = re.compile(r'^(#{1,6})\s+', re.MULTILINE)
EMPTY_BULLET_RE = re.compile(r'^[-•*]\s*[·•]?\s*$', re.MULTILINE)
CN_NUM_RE = re.compile(r'^[一二三四五六七八九十]+')


class Report:
    """收集检查结论，最后统一打印"""

    def __init__(self):
        self.issues = []   # (级别, 描述)
        self.stats = {}

    def warn(self, msg):
        self.issues.append(("⚠️ ", msg))

    def bad(self, msg):
        self.issues.append(("❌", msg))

    def ok(self, msg):
        self.issues.append(("✅", msg))

    def print_out(self, title):
        print(f"\n{'=' * 60}\n体检报告: {title}\n{'=' * 60}")
        for level, msg in self.issues:
            print(f"  {level} {msg}")
        if not self.issues:
            print("  （无输出）")
        if self.stats:
            print(f"  统计: {self.stats}")


def _longest_common(a: str, b: str) -> str:
    """找 a 尾部与 b 头部的最长公共子串（简单 O(n²)，体检用足够）"""
    best = ""
    for i in range(1, min(len(a), len(b)) + 1):
        if a[-i:] == b[:i]:
            best = a[-i:]
    return best


def check_chunks(chunks: list, splitter: TextSplitter, title: str):
    """对一组 (content, meta) 做质量检查并打印报告"""
    rpt = Report()
    contents = [c[0].strip() for c in chunks]
    sizes = [len(c) for c in contents]
    n = len(contents)

    if n == 0:
        rpt.bad("没有切出任何块！")
        rpt.print_out(title)
        return

    # ── 1. 尺寸分布 ──
    rpt.stats = {
        "块数": n,
        "最大": max(sizes),
        "最小": min(sizes),
        "平均": sum(sizes) // n,
    }
    oversize = [i for i, s in enumerate(sizes) if s > splitter.chunk_size]
    undersize = [i for i, s in enumerate(sizes) if s < splitter.min_chunk_size]
    if oversize:
        rpt.bad(f"超长块 {len(oversize)} 个（> {splitter.chunk_size} 字符）: "
                f"索引 {oversize}，来自滑动窗口兜底或合并逻辑，检查切分器是否生效")
    else:
        rpt.ok(f"无超长块（均 ≤ {splitter.chunk_size} 字符）")
    if undersize:
        rpt.warn(f"过短块 {len(undersize)} 个（< {splitter.min_chunk_size} 字符）: "
                 f"索引 {undersize}，短块语义稀薄，考虑调大 min_chunk_size 或合并")
    else:
        rpt.ok(f"无过短块（均 ≥ {splitter.min_chunk_size} 字符）")

    # ── 2. 孤儿标题残留（上次的 bug：下一节标题挂在本块结尾）──
    leaked = []
    for i, c in enumerate(contents):
        last_line = c.rstrip().rsplit("\n", 1)[-1].strip()
        if HEADING_RE.match(last_line):
            leaked.append((i, last_line))
    if leaked:
        rpt.bad("孤儿标题残留（块结尾是标题行，说明标题被切给了前一块）:")
        for i, line in leaked:
            rpt.bad(f"    块[{i}] 结尾 → {line!r}")
    else:
        rpt.ok("无孤儿标题残留")

    # ── 3. 每块是否携带标题上下文（影响 embedding 质量）──
    no_heading = [i for i, c in enumerate(contents) if not HEADING_RE.search(c)]
    if no_heading:
        rpt.warn(f"{len(no_heading)} 个块不含任何标题行: 索引 {no_heading}，"
                 f"这些块缺少章节上下文，可考虑把所属标题钉回块首")
    else:
        rpt.ok("所有块都携带标题上下文")

    # ── 4. 相邻块大段重复（overlap 失控或合并副作用）──
    dup_pairs = []
    for i in range(n - 1):
        tail = contents[i][-100:]
        head = contents[i + 1][:100]
        common = _longest_common(tail, head)
        if len(common) >= 30:
            dup_pairs.append((i, i + 1, common[:40]))
    if dup_pairs:
        rpt.warn(f"发现 {len(dup_pairs)} 对相邻块有大段重复（overlap 或合并副作用）:")
        for a, b, s in dup_pairs:
            rpt.warn(f"    块[{a}]↔块[{b}] 重复片段: {s!r}...")
    else:
        rpt.ok("相邻块无大段重复")

    # ── 5. 噪声行（空 bullet、孤立符号）──
    noisy = [i for i, c in enumerate(contents) if EMPTY_BULLET_RE.search(c)]
    if noisy:
        rpt.warn(f"{len(noisy)} 个块含空 bullet 行（'- ·' 之类）: 索引 {noisy}，"
                 f"建议在 cleaner 里过滤")
    else:
        rpt.ok("无空 bullet 噪声")

    # ── 6. 跨主题检测（块内出现 ≥2 个不同的大节标题）──
    multi_topic = []
    for i, c in enumerate(contents):
        big = set()
        for m in HEADING_RE.finditer(c):
            h = m.group(0).lstrip('# ').strip()
            if CN_NUM_RE.match(h):
                big.add(h[:h.index('、') + 1] if '、' in h else h)
        if len(big) >= 2:
            multi_topic.append((i, sorted(big)))
    if multi_topic:
        rpt.warn("以下块包含多个大节标题（可能跨主题，embedding 语义被稀释）:")
        for i, hs in multi_topic:
            rpt.warn(f"    块[{i}] → {hs}")
    else:
        rpt.ok("无跨主题块")

    # ── 逐块预览 ──
    print(f"\n{'─' * 60}\n逐块预览（{n} 块）\n{'─' * 60}")
    for i, (c, meta) in enumerate(chunks):
        first = c.strip().split("\n")
        print(f"  [{i:>2}] {len(c):>4}字 | {first}")

    rpt.print_out(title)


def inspect_file(path: str):
    """模式1：解析 → 清洗 → 只走切分（不入库）→ 体检"""
    import importlib

    if path.lower().endswith((".md", ".txt")):
        with open(path, encoding="utf-8") as f:
            text = f.read()
    else:
        try:
            mod = importlib.import_module(PARSER_IMPORT)
            parser_cls = getattr(mod, PARSER_CLASS)
        except (ImportError, AttributeError) as e:
            print(f"❌ 无法加载解析器（{PARSER_IMPORT}.{PARSER_CLASS}）: {e}")
            print("   请修改文件顶部的 PARSER_IMPORT / PARSER_CLASS 配置，")
            print("   或把 PDF 内容粘贴成 .md/.txt 文件后重跑模式1。")
            return
        parser = parser_cls()
        result = parser.parser.parse(path)
        # 兼容不同返回形式：对象 / dict / 纯字符串
        if isinstance(result, str):
            parsed = None
            text = result
        elif isinstance(result, dict):
            parsed = None
            text = result.get("content") or result.get("text") or ""
        else:
            parsed = result
            text = getattr(result, "content", None) or getattr(result, "text", "")

        # 与 pipeline 一致：解析后先清洗，再从 pages 重新拼全文
        if parsed is not None and getattr(parsed, "pages", None):
            try:
                from my_financial_assistant.core.rag.cleaner import clean_document
                r = clean_document(parsed.pages, is_ppt_style=False, keep_lines=None)
                text = "\n".join(p.get("text", "") for p in r.pages)
                if r.aborted:
                    print("⚠️ 清洗被熔断，使用未清洗文本")
            except ImportError:
                print("⚠️ 找不到 cleaner，跳过清洗（体检结果可能与库内有差异）")

    if not text or not text.strip():
        print("❌ 解析/清洗后文本为空，请检查解析器返回结构")
        return

    # 清洗拼出 text 之后
    text = join_broken_paragraphs(text)
    text = collapse_cjk_spaces(text)

    splitter = TextSplitter()
    raw = splitter.split("INSPECT", text)
    check_chunks([(c.content, c.metadata) for c in raw], splitter, f"文件: {path}")



def inspect_db():
    """模式2：从 Qdrant 读已入库的所有 chunk，逐文档体检"""
    try:
        from qdrant_client import QdrantClient
    except ImportError:
        print("❌ 缺少 qdrant_client：pip install qdrant-client")
        return

    client = QdrantClient(host="localhost", port=6333)
    collection = "financial_docs"   # ← 集合名如不同请改

    try:
        total = client.count(collection_name=collection).count
    except Exception as e:
        print(f"❌ 无法访问集合 {collection}: {e}")
        return
    if total == 0:
        print("库里没有文档。请先重新入库，再跑本脚本。")
        return
    print(f"集合 {collection} 共 {total} 个 chunk，开始拉取...")

    by_doc: dict = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in points:
            pl = p.payload or {}
            src = pl.get("source_name") or pl.get("file_name") or pl.get("source") or "未知文档"
            text = pl.get("text") or pl.get("content") or pl.get("chunk_text") or ""
            by_doc.setdefault(src, []).append((text, pl))
        if offset is None:
            break

    if not by_doc:
        print("拉到了数据但没识别出文档名字段，请检查 payload 字段名（source_name/text 等）")
        return

    splitter = TextSplitter()
    for src, chunks in by_doc.items():
        chunks.sort(key=lambda x: x[1].get("chunk_index", 0))
        check_chunks(chunks, splitter, f"库内文档: {src}（{len(chunks)} 块）")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    if sys.argv[1] == "--db":
        inspect_db()
    else:
        inspect_file(sys.argv[1])
