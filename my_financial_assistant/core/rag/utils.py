"""RAG 模块的通用小工具"""
import os


def make_doc_id(file_path: str) -> str:
    """根据文件路径生成文档 id：文件名去掉扩展名。"""
    return os.path.splitext(os.path.basename(file_path))[0]
