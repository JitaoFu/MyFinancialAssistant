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


@dataclass
class Chunk:
    content: str
    meta: dict = field(default_factory=dict)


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
    # 阶段一：按标题把全文切成 [(heading, body_lines), ...] 段落序列
    # heading 为 None 表示文档开头无标题的前导正文
    # ------------------------------------------------------------------
    def _segment(self, lines: List[str]) -> List[Tuple[Optional[str], List[str]]]:
        segments: List[Tuple[Optional[str], List[str]]] = []
        cur_heading: Optional[str] = None
        cur_body: List[str] = []

        for raw in lines:
            line = raw.rstrip()
            if self._is_heading(line):
                # 遇到新标题：收束上一段
                segments.append((cur_heading, cur_body))
                cur_heading, cur_body = line, []
            else:
                cur_body.append(line)
        segments.append((cur_heading, cur_body))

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
        if len(body) <= self.chunk_size:
            pieces = [body]
        else:
            pieces = []
            start = 0
            n = len(body)
            while start < n:
                end = min(start + self.chunk_size, n)
                # 尽量在换行处断开，避免切碎句子
                if end < n:
                    nl = body.rfind("\n", start + self.chunk_size // 2, end)
                    if nl > start:
                        end = nl + 1
                pieces.append(body[start:end].strip())
                if end >= n:
                    break
                start = max(end - self.chunk_overlap, start + 1)
            pieces = [p for p in pieces if p]

        # 标题钉回：每块头部带上所属标题（去重）
        if heading:
            pieces = [
                p if p.startswith(heading) else f"{heading}\n\n{p}"
                for p in pieces
            ]
        return pieces

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def split(self, text: str, doc_id: str = "") -> List[Chunk]:
        if not text or not text.strip():
            return []

        lines = text.splitlines()
        segments = self._segment(lines)

        chunks: List[Chunk] = []
        pending_orphans: List[str] = []  # 连续出现的孤儿标题（如“附件：\n一、xxx”）

        for idx, (heading, body_lines) in enumerate(segments):
            pieces = self._chunk_body(heading, body_lines)

            if not pieces:
                # 该段只有标题没有正文 → 孤儿标题，暂存等待归属下一段
                if heading:
                    pending_orphans = pending_orphans or []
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

            for p in pieces:
                chunks.append(Chunk(content=p, meta={}))


        # 文档末尾的孤儿标题：生成独立占位块，信息不丢失
        if pending_orphans:
            content = "\n".join(pending_orphans)
            logger.warning(
                f"[{doc_id}] 文档末尾孤儿标题，生成独立占位块: {content!r}"
            )
            chunks.append(Chunk(content=content, meta={"orphan_heading": True}))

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