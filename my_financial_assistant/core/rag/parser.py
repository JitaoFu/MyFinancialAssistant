"""文档解析器 - 基于 Docling，支持 PDF / Word / HTML 多格式"""
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

try:
    from docling.datamodel.settings import settings
    from docling.document_converter import DocumentConverter
    HAS_DOCLING = True
except ImportError:
    HAS_DOCLING = False


@dataclass
class ParsedDocument:
    """解析后的文档结构"""
    doc_id: str
    doc_type: str
    title: str
    content: str
    pages: List[Dict] = field(default_factory=list)


class DocumentParser:
    """基于 Docling 的文档解析器，支持 PDF / Word / HTML。"""

    def __init__(self, model_path: Optional[str] = None):
        if not HAS_DOCLING:
            raise ImportError("请安装 docling: pip install docling")

        if model_path:
            # 使用本地模型，避免联网下载
            settings.artifacts_path = Path(model_path)

        self.converter = DocumentConverter()
        logger.info("DocumentParser 初始化完成 (Docling)")

    def parse(
            self,
            file_path: str,
            doc_type: str = "policy",
            doc_id: Optional[str] = None,
    ) -> ParsedDocument:
        """解析文档，返回结构化 ParsedDocument。"""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        if doc_id is None:
            doc_id = path.stem

        logger.info(f"正在解析文档: {file_path} (type={doc_type}, id={doc_id})")

        result = self.converter.convert(str(path))
        document = result.document

        # ========== 提取页面内容 ==========
        pages: List[Dict] = []
        full_lines: List[str] = []

        md = ""
        try:
            md = document.export_to_markdown()
        except Exception as e:
            logger.warning(f"export_to_markdown 失败: {e}")

        if md.strip():
            # Docling markdown 中用 <!-- PageBreak --> 分隔页面（如可用）
            page_texts = re.split(r'<!--\s*PageBreak\s*-->', md)
            for i, pt in enumerate(page_texts):
                pt = pt.strip()
                pages.append({"page": i + 1, "text": pt})
                if pt:
                    full_lines.append(pt)
        else:
            # 降级方案
            fallback = str(document)
            full_lines.append(fallback)
            pages.append({"page": 1, "text": fallback})

        content = "\n\n".join(full_lines)

        # 提取标题：取第一行非空、非分隔线的内容，并限长
        title = ""
        for line in content.split("\n"):
            line = line.strip().lstrip("#").strip()
            # 跳过空行和分隔线（--- *** ___ 等）
            if not line or set(line) <= {"-", "*", "_", " "}:
                continue
            title = line[:50]        # 保险丝：再长也只取前 50 字
            break


        logger.info(
                f"文档解析完成: {doc_id}, 标题={title[:50]}, "
                f"共 {len(pages)} 页, 文本长度={len(content)}"
            )

        return ParsedDocument(
            doc_id=doc_id,
            doc_type=doc_type,
            title=title,
            content=content,
            pages=pages,
        )
