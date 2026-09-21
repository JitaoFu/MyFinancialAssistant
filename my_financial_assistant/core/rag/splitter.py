# -*- coding: utf-8 -*-
"""
splitter.py — 标题感知文档切分器（修复版）

核心变更：
1. 切分逻辑重构为「按标题分段 → 段内按长度切块 → 标题钉在每块头部」，
   从结构上保证标题永远不会出现在 chunk 尾部。
2. 孤儿标题（后面没有正文的标题）不再追加到上一块尾部，
   而是前移合并到下一段首块；文档末尾的孤儿标题生成独立
   占位块并打上 meta["orphan_heading"]=True，信息零丢失。
3. 收紧标题判定：数字编号行需通过防误判校验（不以句号/逗号等结尾、
   长度不超过上限），减少政策文件正文列表项被误判为标题。
4. 表格感知切块：Markdown 表格（连续 | 开头的行）作为原子单元参与
   组块，绝不拦腰截断；超过 chunk_size 的大表按「行」切分，每个
   续表自动重复表头行，保证任何一块都能独立解读列含义。
   块间重叠（overlap）只在纯文本尾部之间传递，表格行绝不跨块复制。
5. 页眉噪声过滤：docling 会把 PDF 每页的网址页眉（## 网址： www.xxx.com）
   和页码（## 12）提升为 Markdown 标题；一旦钉回会污染后续所有块。
   这类"标题外形、内容为零信息"的行在分段前整行丢弃。
6. 上下文前缀（Contextual Retrieval）：分段时维护标题层级栈，
   每块头部拼【文档名 > 祖先章节】前缀，给机构名录类"正文零语义钩"
   的块补上文档/章节身份；Chunk 同步携带 doc_id/chunk_id/metadata，
   与 pipeline / BM25Store 的入库契约对齐。
"""

import re
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 标题识别规则
# ---------------------------------------------------------------------------
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+\S.*")  # Markdown 标题

# 中文公文/政策文件标题：第一章 / 一、 / （一） / 第一条 等
_CN_HEADING_RE = re.compile(
    r"^(?:"
    r"第[一二三四五六七八九十百千0-9]+[章篇节条]"
    r"|[一二三四五六七八九十]+、"
    r"|[（(][一二三四五六七八九十]+[）)]"
    r")\s*\S.*"
)

# 任务一： / 专栏2： / 附件： 等专项标题
_TASK_HEADING_RE = re.compile(
    r"^(?:任务|专栏|附件|附表|附录)[一二三四五六七八九十0-9]*\s*[：:]\s*\S.*"
)

# 数字编号标题：1. xxx / 1、xxx —— 需额外防误判校验
_NUM_HEADING_RE = re.compile(r"^\d+[\.、．]\s*\S.*")

_HEADING_MAX_LEN = 40          # 超过此长度的行不视为标题
_BODY_END_CHARS = "。，；,;：:！!？?"  # 以这些字符结尾的数字行视为正文而非标题

# 页眉/页脚噪声行（标题外形、零信息内容）：## 网址： www.xxx.com / ## 12
# 正文里机构名录的网址行不是整行标题形态，不会被误伤。
# 注意 docling 有时把网址页眉折成两行（## 网址： + ## fund.xxx.com），
# 因此裸"网址："标题和"整行只是一个域名"的标题同样算噪声。
_NOISE_LINE_RE = re.compile(
    r"^#{1,6}\s*(?:"
    r"[（(]?\s*\d{1,4}\s*[）)]?\s*"                           # 纯页码（含"## （ 57"折行残片）
    r"|(?:网址|网站|邮箱|电子邮箱)\s*[:：]?\s*"               # 裸"网址："（折行残留）
    r"|(?:网址|网站|邮箱|电子邮箱)?\s*[:：]?\s*(?:https?://|www\.)\S*"  # 网址页眉
    r"|[\w.-]+\.(?:com|cn|net|org|gov|edu)(?:\.[a-z]{2})?(?:/\S*)?"     # 整行域名
    r"|[\W_]{0,2}"            # 残片标题（如 docling 折行留下的"## （"）：不足 2 个有效字符
    r")\s*$"
)

# Markdown 表格分隔行：|---|---| 或 docling 风格的 |------（可无闭合竖线）
_TABLE_SEP_RE = re.compile(r"^\|[\s\-:|]+\|?\s*$")


def _is_table_line(line: str) -> bool:
    """判断一行是否属于 Markdown 表格（表头/分隔行/数据行）。"""
    return line.lstrip().startswith("|")


_MULTI_SPACE_RE = re.compile(r" {2,}")
_DOT_LEADER_RE = re.compile(r"\.{4,}")      # 目录点线：........
_LONG_DASH_RE = re.compile(r"-{3,}")        # 分隔行长横线：----------


def _normalize_line(line: str) -> str:
    """行级规整：去尾部空格；表格行额外压缩对齐空格与装饰字符。

    docling 等解析器会把单元格 pad 到固定终端宽度（行尾/单元格间大量
    空格，单行可达 450+ 字）；目录表的点线 leader 和分隔行的长横线
    同样是纯装饰。Markdown 表格不依赖这些字符对齐，压缩后行长大幅
    下降、信息密度提升，且标题/页码/列结构全部保留。
    """
    line = line.rstrip()
    if _is_table_line(line):
        line = _MULTI_SPACE_RE.sub(" ", line)
        if _TABLE_SEP_RE.match(line):
            line = _LONG_DASH_RE.sub("---", line)   # 分隔行压成标准形态
        else:
            line = _DOT_LEADER_RE.sub("...", line)  # 目录点线只留省略号
    return line


@dataclass
class Chunk:
    """切分结果块。

    content   : 块文本（含上下文前缀 + 钉回标题），给 embedding/BM25/LLM 看
    doc_id    : 所属文档 ID
    chunk_id  : 块级唯一 ID，格式 "{doc_id}#{序号}"
    metadata  : 结构化字段（doc_type/title/source_name 等），不参与语义匹配，
                供 Qdrant payload 过滤、BM25 doc_type 过滤、来源标注使用
    """
    content: str
    doc_id: str = ""
    chunk_id: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def meta(self) -> dict:
        """兼容旧字段名。"""
        return self.metadata


class TextSplitter:
    def __init__(
            self,
            chunk_size: int = 800,        # 单块目标字符数（按您的 config 调整）
            chunk_overlap: int = 120,     # 相邻块重叠字符数
            min_chunk_size=50,      # 小于此长度的碎块向前合并
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    # ------------------------------------------------------------------
    # 标题判定（inspect_chunks.py 可直接复用本静态方法保持口径一致）
    # ------------------------------------------------------------------
    @staticmethod
    def _is_heading(line: str) -> bool:
        line = line.strip()
        if not line or len(line) > _HEADING_MAX_LEN:
            return False

        # 通用防误判：以句读标点结尾的一定是正文
        if line.endswith(_BODY_END_CHARS):
            return False
        if "。" in line or "，" in line:
            return False

        if _MD_HEADING_RE.match(line):
            return True
        if _CN_HEADING_RE.match(line):
            return True
        if _TASK_HEADING_RE.match(line):
            return True
        if _NUM_HEADING_RE.match(line):
            return True
        return False

    @staticmethod
    def _has_heading(text: str) -> bool:
        """检查文本前几行是否已含标题（避免重复钉回）。"""
        for ln in text.splitlines()[:3]:
            if TextSplitter._is_heading(ln):
                return True
        return False

    # ------------------------------------------------------------------
    # 标题层级推断：数字越小层级越高。docling 输出里 MD 的 # 数不可靠
    # （常常通篇 ##），中文公文按 第X部分/章 < 第X节/一、 < （一） < 1. 分级
    # ------------------------------------------------------------------
    _CN_PART_RE = re.compile(r"^第[一二三四五六七八九十百千0-9]+(?:部分|篇|章)")
    _CN_SECTION_RE = re.compile(r"^第[一二三四五六七八九十百千0-9]+节")

    @staticmethod
    def _heading_level(line: str) -> int:
        text = re.sub(r"^#{1,6}\s*", "", line.strip())
        if TextSplitter._CN_PART_RE.match(text):
            return 1
        if TextSplitter._CN_SECTION_RE.match(text):
            return 2
        if re.match(r"^[一二三四五六七八九十]+、", text):
            return 2
        if re.match(r"^[（(][一二三四五六七八九十]+[）)]", text):
            return 3
        if re.match(r"^\d+[\.、．]", text):
            return 4
        return 3      # 无法归类的标题按三级处理

    @staticmethod
    def _format_context_prefix(doc_name: str, path: List[str]) -> str:
        """拼上下文前缀：【文档名 > 一级标题 > 二级标题】，控制在一行短文本。

        这是 Contextual Retrieval 的做法：给每个块补上文档/章节身份，
        让 embedding 和 BM25 能匹配到"机构名录"这类正文零语义钩的块。
        """
        def clean(h: str) -> str:
            h = re.sub(r"^#{1,6}\s*", "", h).strip()
            return _MULTI_SPACE_RE.sub(" ", h)

        parts = ([doc_name] if doc_name else []) + [clean(h) for h in path]
        if not parts:
            return ""
        prefix = "【" + " > ".join(parts) + "】"
        if len(prefix) > 60 and len(parts) > 2:     # 过长则省略中间层级
            prefix = f"【{parts[0]} > … > {parts[-1]}】"
        return prefix

    # ------------------------------------------------------------------
    # 阶段一：按标题把全文切成 [(heading, body_lines, ancestor_path), ...]
    # heading 为 None 表示文档开头无标题的前导正文；
    # ancestor_path 为该段所属标题的祖先链（不含自身），供上下文前缀使用
    # ------------------------------------------------------------------
    def _segment(self, lines: List[str]) -> List[Tuple[Optional[str], List[str], List[str]]]:
        segments: List[Tuple[Optional[str], List[str], List[str]]] = []
        cur_heading: Optional[str] = None
        cur_body: List[str] = []
        cur_path: List[str] = []
        stack: List[Tuple[int, str]] = []   # (层级, 标题文本) 祖先栈

        for raw in lines:
            line = raw.rstrip()
            if self._is_heading(line):
                # 遇到新标题：收束上一段
                segments.append((cur_heading, cur_body, cur_path))
                lvl = self._heading_level(line)
                while stack and stack[-1][0] >= lvl:
                    stack.pop()
                cur_path = [t for _, t in stack]     # 祖先不含自身
                stack.append((lvl, line))
                cur_heading, cur_body = line, []
            else:
                cur_body.append(line)
        segments.append((cur_heading, cur_body, cur_path))

        # 丢弃最前面的空段（文档以标题开头时产生）
        if segments and segments[0][0] is None and not "".join(segments[0][1]).strip():
            segments.pop(0)
        return segments

    # ------------------------------------------------------------------
    # 阶段二：段内按长度切块，标题钉在每块头部
    # ------------------------------------------------------------------
    def _chunk_body(self, heading: Optional[str], body_lines: List[str]) -> List[str]:
        body = "\n".join(body_lines).strip()
        if not body:
            return []

        pieces = self._pack_units(body)
        pieces = self._apply_overlap(pieces)

        # 标题钉回：每块头部带上所属标题（去重）
        if heading:
            pieces = [
                p if p.startswith(heading) else f"{heading}\n\n{p}"
                for p in pieces
            ]
        return pieces

    # ------------------------------------------------------------------
    # 单元划分：把正文切成 文本段 / 表格块 交替的单元序列。
    # 表格块 = 连续的 | 开头行，是切块的最小完整单元（不可拦腰截断）。
    # ------------------------------------------------------------------
    @staticmethod
    def _split_units(body: str) -> List[Tuple[str, str]]:
        units: List[Tuple[str, str]] = []
        cur_kind: Optional[str] = None
        cur: List[str] = []
        for ln in body.split("\n"):
            kind = "table" if _is_table_line(ln) else "text"
            if kind == cur_kind:
                cur.append(ln)
            else:
                if cur:
                    units.append((cur_kind, "\n".join(cur)))
                cur_kind, cur = kind, [ln]
        if cur:
            units.append((cur_kind, "\n".join(cur)))
        return units

    # ------------------------------------------------------------------
    # 组块：贪心把单元装入 chunk。
    # - 表格优先整体放入当前块；放不下则独占一块；独占也放不下才按行拆。
    # - 文本按行累加，超长单行（长段落）退化为字符滑窗兜底。
    # ------------------------------------------------------------------
    def _pack_units(self, body: str) -> List[str]:
        pieces: List[str] = []
        cur = ""

        def flush():
            nonlocal cur
            if cur.strip():
                pieces.append(cur.strip())
            cur = ""

        for kind, unit in self._split_units(body):
            if kind == "table":
                candidate = f"{cur}\n{unit}" if cur else unit
                if len(candidate) <= self.chunk_size:
                    cur = candidate
                    continue
                flush()
                if len(unit) <= self.chunk_size:
                    pieces.append(unit)          # 表格整体独占一块
                else:
                    pieces.extend(self._split_table(unit))  # 大表按行拆
            else:
                for ln in unit.split("\n"):
                    candidate = f"{cur}\n{ln}" if cur else ln
                    if len(candidate) <= self.chunk_size:
                        cur = candidate
                    else:
                        flush()
                        if len(ln) > self.chunk_size:
                            # 无换行可用的超长段落：字符滑窗兜底
                            pieces.extend(self._split_long_line(ln))
                        else:
                            cur = ln
        flush()
        return pieces

    # ------------------------------------------------------------------
    # 大表按行切分：每个续表自动重复表头（表头行 + 分隔行），
    # 保证任何一块都能独立解读列含义；表格行本身绝不截断。
    # ------------------------------------------------------------------
    def _split_table(self, table: str) -> List[str]:
        lines = table.split("\n")
        header_lines: List[str] = []
        if lines and _is_table_line(lines[0]):
            header_lines.append(lines[0])
            if len(lines) > 1 and _TABLE_SEP_RE.match(lines[1].strip()):
                header_lines.append(lines[1])
        rows = lines[len(header_lines):]
        header = "\n".join(header_lines)

        parts: List[str] = []
        cur = header
        for row in rows:
            candidate = f"{cur}\n{row}" if cur else row
            if cur and len(candidate) > self.chunk_size:
                parts.append(cur)
                cur = header
                candidate = f"{cur}\n{row}" if cur else row
                if len(row) > self.chunk_size:
                    logger.warning(
                        f"表格单行超长（{len(row)}字），无法继续拆分，原样保留"
                    )
            cur = candidate
        if cur and cur != header:
            parts.append(cur)
        if len(parts) > 1:
            logger.info(
                f"大表按行切分: {len(table)}字 → {len(parts)} 个续表（表头已重复）"
            )
        return parts

    # ------------------------------------------------------------------
    # 无换行长段落的字符滑窗兜底（尽量在句读处断开）
    # ------------------------------------------------------------------
    def _split_long_line(self, line: str) -> List[str]:
        pieces: List[str] = []
        start, n = 0, len(line)
        while start < n:
            end = min(start + self.chunk_size, n)
            if end < n:
                # 优先在句读标点处断开
                cut = -1
                for ch in "。；;！!？?":
                    cut = max(cut, line.rfind(ch, start + self.chunk_size // 2, end))
                if cut > start:
                    end = cut + 1
            pieces.append(line[start:end].strip())
            start = end
        return [p for p in pieces if p]

    # ------------------------------------------------------------------
    # 块间重叠：只把上一块的【纯文本尾部】传递给下一块，
    # 前块以表格行结尾时不复制（表行跨块重复会破坏续表结构）。
    # ------------------------------------------------------------------
    def _apply_overlap(self, pieces: List[str]) -> List[str]:
        if self.chunk_overlap <= 0 or len(pieces) < 2:
            return pieces
        out = [pieces[0]]
        for cur in pieces[1:]:
            prev = out[-1]
            last_line = prev.rstrip().rsplit("\n", 1)[-1]
            if _is_table_line(last_line):
                out.append(cur)
                continue
            tail = prev[-self.chunk_overlap:]
            nl = tail.find("\n")
            if nl >= 0:
                tail = tail[nl + 1:]          # 在行边界切齐，不带半行
            tail = tail.strip()
            # 超长行滑窗块没有换行：tail 仍是整段截取，原样使用
            if not tail or cur.startswith(tail):
                out.append(cur)
                continue
            if len(cur) + len(tail) + 1 > self.chunk_size * 1.1:
                out.append(cur)               # 注入会导致明显超长则放弃重叠
                continue
            out.append(f"{tail}\n{cur}")
        return out

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def split(self, text: str, doc_id: str = "",
              metadata: Optional[dict] = None) -> List[Chunk]:
        """切分入口。

        text     : 文档全文
        doc_id   : 文档 ID（用于日志、chunk_id、上下文前缀的兜底名字）
        metadata : 调用方传入的结构化字段（doc_type/title/source_name 等），
                   原样透传到每个 Chunk.metadata，不参与切分逻辑
        """
        if not text or not text.strip():
            return []

        base_meta = dict(metadata or {})
        # 上下文前缀里的文档名：优先用给人看的 title，兜底 doc_id
        doc_name = base_meta.get("title") or doc_id

        lines = [_normalize_line(l) for l in text.splitlines()]
        # 页眉/页码噪声整行丢弃（## 网址：... / ## 12 / ## （），避免被判为标题钉回污染
        before = len(lines)
        lines = [l for l in lines if not _NOISE_LINE_RE.match(l.strip())]
        if (dropped := before - len(lines)) > 0:
            logger.info(f"[{doc_id}] 丢弃页眉/页码噪声行 {dropped} 行")
        segments = self._segment(lines)

        chunks: List[Chunk] = []
        pending_orphans: List[str] = []  # 连续出现的孤儿标题（如“附件：\n一、xxx”）

        for idx, (heading, body_lines, path) in enumerate(segments):
            pieces = self._chunk_body(heading, body_lines)

            if not pieces:
                # 该段只有标题没有正文 → 孤儿标题，暂存等待归属下一段
                if heading:
                    pending_orphans.append(heading)
                    logger.info(
                        f"[{doc_id}] 检测到孤儿标题（暂存待前移）: {heading!r}"
                    )
                continue

            if pending_orphans:
                # 把暂存的孤儿标题按层级顺序合并到本段首块头部。
                # 孤儿标题在文档顺序上先于本段标题出现，且几乎总是其上级，
                # 因此必须放在最前面；首块已钉的"本段标题"和孤儿标题
                # 是两行不同文本，前置不会造成重复钉回。
                # 标题行之间用单个 \n 相连，\n\n 空行只保留在标题与正文之间。
                merged = "\n".join(pending_orphans)
                first = pieces[0]
                head, sep, rest = first.partition("\n\n")
                if sep:
                    # first = "已钉标题\n\n正文..." → 标题行紧挨，正文前保留空行
                    pieces[0] = f"{merged}\n{head}{sep}{rest}"
                else:
                    # first 无钉标题（本段无 heading），标题与正文之间留一个空行
                    pieces[0] = f"{merged}\n\n{first}"
                logger.info(
                    f"[{doc_id}] 孤儿标题已前移合并到块 #{len(chunks)}: "
                    f"{pending_orphans!r}"
                )
                pending_orphans = []

            # 上下文前缀：【文档名 > 祖先章节】，补文档/章节身份（Contextual Retrieval）
            prefix = self._format_context_prefix(doc_name, path)
            for p in pieces:
                content = f"{prefix}\n{p}" if prefix else p
                chunks.append(Chunk(content=content, metadata=dict(base_meta)))


        # 文档末尾的孤儿标题：生成独立占位块，信息不丢失
        if pending_orphans:
            content = "\n".join(pending_orphans)
            logger.warning(
                f"[{doc_id}] 文档末尾孤儿标题，生成独立占位块: {content!r}"
            )
            chunks.append(Chunk(content=content,
                                metadata={**base_meta, "orphan_heading": True}))

        # 阶段三：碎块向前合并（安全网）
        merged_chunks: List[Chunk] = []
        for c in chunks:
            if (
                    merged_chunks
                    and len(c.content) < self.min_chunk_size
                    and not c.meta.get("orphan_heading")
            ):
                merged_chunks[-1].content += "\n\n" + c.content
            else:
                merged_chunks.append(c)

        # 后处理校验：确保没有任何块以标题行结尾
        for i, c in enumerate(merged_chunks):
            if c.meta.get("orphan_heading"):
                continue
            last_line = c.content.rstrip().rsplit("\n", 1)[-1].strip()
            if self._is_heading(last_line) and last_line != c.content.strip():
                logger.warning(
                    f"[{doc_id}] 安全网触发：剥离块 #{i} 尾部标题 {last_line!r}"
                )
                c.content = c.content[: c.content.rfind(last_line)].rstrip()

        # 统一赋 doc_id / chunk_id（等合并结束、序号稳定后再生成）
        for i, c in enumerate(merged_chunks):
            c.doc_id = doc_id
            c.chunk_id = f"{doc_id}#{i}"

        logger.info(f"[{doc_id}] 切分完成，共 {len(merged_chunks)} 块")
        return merged_chunks


# ---------------------------------------------------------------------------
# 自测：python splitter.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    demo = """一、总体要求
坚持以金融高质量发展为主线，统筹推进各项工作。
二、重点任务
（一）深化金融改革。完善现代金融企业制度，健全公司治理机制。
（二）防范化解风险。压实各方责任，稳妥处置重点领域风险隐患。
三、保障措施
四、附则
"""
    sp = TextSplitter(chunk_size=120, chunk_overlap=20, min_chunk_size=30)
    for i, ck in enumerate(sp.split(demo, doc_id="demo")):
        flag = " [ORPHAN]" if ck.meta.get("orphan_heading") else ""
        print(f"--- chunk #{i}{flag} ---\n{ck.content}\n")