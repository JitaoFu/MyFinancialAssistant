"""文档清洗 - 水印/页眉页脚过滤（常驻工序）

位于解析 (DocumentParser) 与切分 (Chunker) 之间的标准清洗步骤。
策略：单文档内统计行频，双条件（频率+长度）判定水印，删除量熔断防误杀。

用法:
    from .cleaner import clean_watermark

    parsed = parser.parse(file_path, doc_type, doc_id)
    result = clean_watermark(parsed.pages)
    parsed.pages = result.pages
    # result.removed_lines / result.aborted 可用于日志与排查
"""
import logging, re
import pymupdf # PyMuPDF
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

logger = logging.getLogger(__name__)


# ============================================================
# 数据结构
# ============================================================

@dataclass
class CleanResult:
    """清洗结果：清洗后的页列表 + 过程信息（便于日志/排查/调试）"""
    pages: List[Dict]                # 清洗后的页列表，结构与输入一致:
    # [{"page": 1, "text": "..."}, ...]
    removed_lines: Dict[str, int] = field(default_factory=dict)
    # 被删的行 -> 各自被删除的次数
    removed_chars: int = 0           # 实际删除的总字符数
    total_chars: int = 0             # 清洗前全文总字符数
    aborted: bool = False            # True = 触发熔断，本次一行未删


# ============================================================
# 核心函数
# ============================================================

def clean_watermark(
        pages: List[Dict],
        min_repeat: int = 5,
        max_line_len: int = 15,
        max_removal_ratio: float = 0.3,
        keep_lines: Optional[set[str]] = None,
) -> CleanResult:
    """过滤单文档内高频重复的短行（水印/页眉/页脚）。

    四重保险:
    1. 单文档内统计 —— 不跨文档，"股份有限公司"等正常重复不会被误判
    2. 频率+长度双条件 —— cnt>=min_repeat 且 len<=max_line_len 才判为水印
    3. 删除量熔断 —— 拟删除量超过全文 max_removal_ratio 时放弃清洗
                      （宁可脏，不可错）
    4. 白名单 keep_lines —— 显式保护的行永不删除

    Args:
        pages: 解析器输出，[{"page": int, "text": str}, ...]，
               text 为该页全文，内部以 \\n 分行。函数会原地修改其中的 text。
        min_repeat: 行最少重复次数，达到才判定为水印
        max_line_len: 行最大长度（字符数，按 strip 后计），超过则不判为水印
        max_removal_ratio: 拟删除字符数占全文比例的上限，超过则熔断
        keep_lines: 白名单行集合（按 strip 后的行文本匹配），默认 None

    Returns:
        CleanResult: 清洗后的 pages + 过程信息
    """
    keep_lines = keep_lines or set()

    # ---------- 第0步：预处理与空文档短路 ----------
    total_chars = sum(len(p.get("text", "")) for p in pages)
    if total_chars == 0:
        logger.debug("clean_watermark: 空文档，跳过")
        return CleanResult(pages=pages, total_chars=0)

    # ---------- 第1遍：单文档内统计行频 ----------
    line_counter: Counter = Counter()
    for p in pages:
        for line in p.get("text", "").split("\n"):
            line = line.strip()
            if line:                       # 空行不计入
                line_counter[line] += 1

    # ---------- 第2步：双条件判定，再剔除白名单 ----------
    watermark_lines: Set[str] = {
                                    line
                                    for line, cnt in line_counter.items()
                                    if cnt >= min_repeat and len(line) <= max_line_len
                                } - keep_lines

    if not watermark_lines:
        logger.debug("clean_watermark: 未发现水印/页眉页脚")
        return CleanResult(pages=pages, total_chars=total_chars)

    # ---------- 第3步：预估删除量，超阈值则熔断（先算后删） ----------
    est_remove = sum(
        cnt * len(line)
        for line, cnt in line_counter.items()
        if line in watermark_lines
    )
    if est_remove / total_chars > max_removal_ratio:
        logger.warning(
            "clean_watermark: 疑似重复内容占比过高 "
            f"({est_remove}/{total_chars} = {est_remove / total_chars:.0%} "
            f"> 阈值 {max_removal_ratio:.0%})，跳过清洗，请人工检查该文档。"
            f"候选水印行: {sorted(watermark_lines)[:10]}"
        )
        return CleanResult(
            pages=pages,
            total_chars=total_chars,
            aborted=True,
        )

    # ---------- 第4遍：逐页逐行剔除，原地写回 ----------
    removed_lines: Dict[str, int] = {}
    removed_chars = 0
    for p in pages:
        kept: List[str] = []
        for line in p.get("text", "").split("\n"):
            s = line.strip()
            if s and s in watermark_lines:
                removed_lines[s] = removed_lines.get(s, 0) + 1
                removed_chars += len(s)
                # 命中删除名单 → 丢弃（不 append）
            else:
                kept.append(line)          # 保留原行（保留原始缩进/空行）
        p["text"] = "\n".join(kept)

    logger.info(
        f"clean_watermark: 删除 {len(watermark_lines)} 种水印行共 "
        f"{sum(removed_lines.values())} 处 / {removed_chars} 字符 "
        f"({removed_chars / total_chars:.1%})。明细: {removed_lines}"
    )

    return CleanResult(
        pages=pages,
        removed_lines=removed_lines,
        removed_chars=removed_chars,
        total_chars=total_chars,
        aborted=False,
    )


# ============================================================
# 附: PPT 描边修复（行内成对重复合并）——独立工序，可选常驻
# ============================================================
# 注意: 只对 PPT 型 PDF 使用，普通文本不要套。
# 这份针对的是"光模块蓝皮书"那种每个短语都连续出现两遍的情况。

import re as _re

_DOUBLE_PATTERN = _re.compile(
    r'([\u4e00-\u9fa5A-Za-z0-9%：/（）·、．.]{2,}?)\1+'
)


def collapse_doubled_text(text: str) -> str:
    """合并行内紧邻的成对重复文字（PPT 描边/阴影导致的 ×2）。

    例: "光模块行业研究光模块行业研究" -> "光模块行业研究"
    保守策略: 只合并"完全相同且紧邻"的片段；至少 2 字符起（避免误伤
    叠字词如"谢谢"开头的正文中偶然相邻重复的单字——2字符起步本身
    仍有理论误伤面，故建议只在 PPT 型文档上启用，见下方的开关说明）。
    """
    return _DOUBLE_PATTERN.sub(r'\1', text)


def collapse_doubled_pages(pages: List[Dict]) -> List[Dict]:
    """对每页 text 应用行内重复合并（原地修改）。"""
    for p in pages:
        p["text"] = "\n".join(
            collapse_doubled_text(line)
            for line in p.get("text", "").split("\n")
        )
    return pages




def looks_like_ppt(path: str, aspect_threshold: float = 1.5) -> bool:
    """判断 PDF 是否为 PPT 导出型（宽幅横向版面）。

    启发式：取文档内多数页面的宽高比，> 1.5 视为 PPT 型。
    """
    try:
        with pymupdf.open(path) as doc:
            if not doc.page_count:
                return False
            sample = min(5, doc.page_count)
            wide_pages = 0
            for i in range(sample):
                page = doc.load_page(i)
                w, h = page.rect.width, page.rect.height
                if w / h > aspect_threshold:
                    wide_pages += 1
            return wide_pages / sample > 0.5
    except Exception as e:
        logger.warning(f"looks_like_ppt 判定失败，按非 PPT 处理: {e}")
        return False


# ============================================================
# 附: 行级噪声过滤 —— 空 bullet / 孤立符号行（独立工序，常驻）
# ============================================================

# 空 bullet 行: "- ·" "- " "•" "* ·" 之类，解析器产物，对 embedding 是纯噪声
_NOISE_LINE_RE = _re.compile(r'^[-•*]\s*[·•]?\s*$')


def _remove_noise_lines(pages: List[Dict]) -> int:
    """删除各页中的空 bullet 等噪声行（原地修改），返回删除总数。"""
    removed = 0
    for p in pages:
        kept: List[str] = []
        for line in p.get("text", "").split("\n"):
            if _NOISE_LINE_RE.match(line.strip()):
                removed += 1
                continue
            kept.append(line)
        p["text"] = "\n".join(kept)
    return removed


def clean_document(
        pages: List[Dict],
        is_ppt_style: bool = False,
        **kwargs,
) -> CleanResult:
    """常驻入口：解析后、切分前的标准清洗。

    流程: PPT 描边修复(可选) → 行级噪声过滤 → 水印过滤
    注意: 本函数【原地修改】pages 中每页的 text，
          调用方如需全文，应从返回的 result.pages 重新拼接，
          不要再用 parser 之前缓存的 content（那是未清洗的旧文本）。

    Args:
        pages: 解析器输出 [{"page": int, "text": str}, ...]
        is_ppt_style: True 时额外执行行内重复合并
        **kwargs: 透传给 clean_watermark 的参数
    """
    if is_ppt_style:
        pages = collapse_doubled_pages(pages)

    n_noise = _remove_noise_lines(pages)
    if n_noise:
        logger.info(f"clean_document: 删除空 bullet 噪声行 {n_noise} 处")

    return clean_watermark(pages, **kwargs)

# ============================================================
# 附: PDF 断句修复 —— 跨行/跨页被剁开的句子与段落
# ============================================================

def join_broken_paragraphs(text: str) -> str:
    """合并被 PDF 硬换行/分页打断的句子。

    规则：上一行(段)不以句末标点（。！？）结尾、且双方都不是标题/表格行时，
    与下一行直接拼接。空行只有在上段已完结时才保留为段落分隔。
    """
    try:
        from my_financial_assistant.core.rag.splitter import _is_heading
    except ImportError:
        _is_heading = lambda s: s.lstrip().startswith('#')  # noqa: E731

    out: List[str] = []
    for raw in text.split('\n'):
        para = raw.strip()
        if not para:
            if out and out[-1].endswith(('。', '！', '？')):
                out.append('')
            continue
        prev = out[-1] if out else ''
        if (prev
                and not prev.endswith(('。', '！', '？', '：'))
                and not _is_heading(prev)
                and not _is_heading(para)
                and not prev.startswith('|')
                and not para.startswith('|')):
            out[-1] = prev + para          # 中文直接拼接，无需空格
        else:
            out.append(para)
    return '\n'.join(out)


_CJK_SPACE_RE = re.compile(r'(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])')


def collapse_cjk_spaces(text: str) -> str:
    """删除相邻汉字之间的空格（PDF 提取在行尾插入的假空格）。"""
    return _CJK_SPACE_RE.sub('', text)

