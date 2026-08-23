# tests/conftest.py
"""
全局测试 fixtures。
pytest 会自动让此文件中的 fixture 对 tests/ 下所有子目录可见，
无需手动 import。
"""

import pytest, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

@pytest.fixture(autouse=True)
def clean_llm_env(monkeypatch):
    """
    每个测试前清空 LLM 相关环境变量，防止读到本地真实 .env。
    autouse=True 表示自动应用，不用在每个测试里显式声明。
    """
    #TODO 这里的硬编码有待改进
    for key in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL_ID"):
        monkeypatch.delenv(key, raising=False)
    yield
    # teardown 不需要做什么，monkeypatch 会在测试结束后自动还原