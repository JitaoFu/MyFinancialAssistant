"""通用文本切分器 —— 多级递进策略，适配各类中文文档"""

import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    """切分后的文本块"""
    doc_id: str
    chunk_id: str
    content: str
    metadata: dict = field(default_factory=dict)


class TextSplitter:
    """
    通用中文文本切分器。

    分割策略（逐级递进，不依赖特定文档结构）：
      1. Markdown 标题分割（#, ##, ### 等）
      2. 空行 / 段落分割（\\n\\n）
      3. 中文句子分割（。！？；）
      4. 字符滑动窗口兜底

    Args:
        chunk_size:     单块最大字符数
        chunk_overlap:  相邻块重叠字符数
        min_chunk_size: 过短的块合并到前一块
    """

    _HEADING_RE = re.compile(r'^(#{1,6})\s+', re.MULTILINE)
    _SENTENCE_RE = re.compile(r'(?<=[。！？；\n])')

    def __init__(
            self,
            chunk_size: int = 600,
            chunk_overlap: int = 120,
            min_chunk_size: int = 50,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    def split(
            self,
            doc_id: str,
            text: str,
            metadata: Optional[dict] = None,
    ) -> List[TextChunk]:
        """将文本切分为多个 TextChunk。"""
        if not text or not text.strip():
            logger.warning(f"[{doc_id}] 文本为空，跳过切分")
            return []

        metadata = metadata or {}
        raw_chunks = self._split_recursive(text)

        chunks: List[TextChunk] = []
        for i, content in enumerate(raw_chunks):
            content = content.strip()
            if len(content) < self.min_chunk_size and chunks:
                chunks[-1].content += "\n" + content
                continue
            chunks.append(TextChunk(
                doc_id=doc_id,
                chunk_id=f"{doc_id}_chunk_{i}",
                content=content,
                metadata={**metadata, "chunk_index": i},
            ))

        logger.info(
            f"[{doc_id}] 切分完成: {len(chunks)} 块, "
            f"原文 {len(text)} 字符"
        )
        return chunks

    # ------------------------------------------------------------------
    # 内部：多级递进分割
    # ------------------------------------------------------------------
    def _split_recursive(self, text: str) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text]

        # 1️⃣ Markdown 标题
        parts = self._split_by_heading(text)
        if len(parts) > 1:
            return self._flatten([self._split_recursive(p) for p in parts])

        # 2️⃣ 空行 / 段落
        parts = self._split_by_paragraph(text)
        if len(parts) > 1:
            return self._flatten([self._split_recursive(p) for p in parts])

        # 3️⃣ 中文句子
        parts = self._split_by_sentence(text)
        if len(parts) > 1:
            return self._flatten([self._split_recursive(p) for p in parts])

        # 4️⃣ 字符滑动窗口兜底
        return self._split_by_window(text)

    def _split_by_heading(self, text: str) -> List[str]:
        lines = text.split('\n')
        parts: List[str] = []
        current: List[str] = []
        for line in lines:
            if self._HEADING_RE.match(line) and current:
                parts.append('\n'.join(current))
                current = []
            current.append(line)
        if current:
            parts.append('\n'.join(current))
        return parts if len(parts) > 1 else [text]

    def _split_by_paragraph(self, text: str) -> List[str]:
        parts = re.split(r'\n{2,}', text)
        parts = [p for p in parts if p.strip()]
        return parts if len(parts) > 1 else [text]

    def _split_by_sentence(self, text: str) -> List[str]:
        parts = self._SENTENCE_RE.split(text)
        parts = [p for p in parts if p.strip()]
        return parts if len(parts) > 1 else [text]

    def _split_by_window(self, text: str) -> List[str]:
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunks.append(text[start:end])
            start = end - self.chunk_overlap
        return chunks

    @staticmethod
    def _flatten(nested: List) -> List[str]:
        result = []
        for item in nested:
            if isinstance(item, list):
                result.extend(item)
            else:
                result.append(item)
        return result