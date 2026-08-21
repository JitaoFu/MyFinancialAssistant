# tests/core/test_llm.py
"""测试 my_financial_assistant/core/llm.py"""
from unittest.mock import MagicMock, patch

import pytest

from my_financial_assistant.core.llm import LLMClient, LLMBaseConfig


def _set_full_env(monkeypatch):
    """三个必填变量一次设齐的辅助函数，减少重复"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("LLM_MODEL_ID", "deepseek-chat")


# ============================================================
# 第一组：parse_api_and_url —— 纯逻辑，不碰网络
# ============================================================
class TestParseApiAndUrl:
    def _bare_client(self):
        """绕过 __init__（会真连 OpenAI），拿到能调方法的空壳实例"""
        return LLMClient.__new__(LLMClient)

    def test_valid_config_returns_llmbaseconfig(self, monkeypatch):
        _set_full_env(monkeypatch)

        cfg = self._bare_client().parse_api_and_url()

        assert isinstance(cfg, LLMBaseConfig)
        assert cfg.api_key == "sk-test-key"
        assert cfg.base_url == "https://api.example.com/v1"
        assert cfg.model_id == "deepseek-chat"

    def test_missing_api_key_raises(self, monkeypatch):
        monkeypatch.setenv("LLM_BASE_URL", "https://api.example.com")
        monkeypatch.setenv("LLM_MODEL_ID", "deepseek-chat")

        with pytest.raises(ValueError, match="LLM_API_KEY"):
            self._bare_client().parse_api_and_url()

    def test_missing_base_url_raises(self, monkeypatch):
        monkeypatch.setenv("LLM_API_KEY", "sk-key")
        monkeypatch.setenv("LLM_MODEL_ID", "deepseek-chat")

        with pytest.raises(ValueError, match="LLM_BASE_URL"):
            self._bare_client().parse_api_and_url()

    def test_missing_model_id_raises(self, monkeypatch):
        """新增：model_id 也是必填，漏了要报"""
        monkeypatch.setenv("LLM_API_KEY", "sk-key")
        monkeypatch.setenv("LLM_BASE_URL", "https://api.example.com")

        with pytest.raises(ValueError, match="LLM_MODEL_ID"):
            self._bare_client().parse_api_and_url()

    def test_all_missing_lists_all_three(self):
        """在环境变量完全未设置的情况下"""
        with pytest.raises(ValueError) as exc_info:
            self._bare_client().parse_api_and_url()
        msg = str(exc_info.value)
        assert "LLM_API_KEY" in msg
        assert "LLM_BASE_URL" in msg
        assert "LLM_MODEL_ID" in msg

    def test_blank_value_treated_as_missing(self, monkeypatch):
        """纯空格不能崩，要被当成缺失并友好报错"""
        monkeypatch.setenv("LLM_API_KEY", "   ")
        monkeypatch.setenv("LLM_BASE_URL", "https://api.example.com")
        monkeypatch.setenv("LLM_MODEL_ID", "deepseek-chat")

        with pytest.raises(ValueError, match="LLM_API_KEY"):
            self._bare_client().parse_api_and_url()




# ============================================================
# 第二组：__init__ —— 验证 OpenAI 客户端被正确组装
# ============================================================
class TestLLMClientInit:
    @patch("my_financial_assistant.core.llm.OpenAI")
    def test_init_creates_openai_without_model_id(self, mock_openai_cls, monkeypatch):
        """
        问题 2 的回归：OpenAI(...) 绝不能传 model_id，
        否则真实运行时直接 TypeError
        """
        _set_full_env(monkeypatch)

        client = LLMClient()

        mock_openai_cls.assert_called_once_with(
            api_key="sk-test-key",
            base_url="https://api.example.com/v1",
        )
        # 确认 model_id 存在 config 里，而不是塞给 OpenAI
        assert client.config.model_id == "deepseek-chat"

    def test_init_without_env_raises_value_error(self):
        """必须是 ValueError（友好提示），不是 AttributeError"""
        with pytest.raises(ValueError):
            LLMClient()


# ============================================================
# 第三组：chat —— mock 网络，验证重试 + 参数传递
# ============================================================
class TestChat:
    @pytest.fixture
    def client(self, monkeypatch):
        _set_full_env(monkeypatch)
        with patch("my_financial_assistant.core.llm.OpenAI"):
            return LLMClient()


    def test_chat_returns_message_on_success(self, client):
        fake_message = MagicMock(content="你好")
        client.client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=fake_message)]
        )

        result = client.chat([{"role": "user", "content": "hi"}])

        assert result.content == "你好"
        assert client.client.chat.completions.create.call_count == 1


    @patch("my_financial_assistant.core.llm.time.sleep")
    def test_chat_retries_then_succeeds(self, mock_sleep, client):
        fake_message = MagicMock(content="ok")
        client.client.chat.completions.create.side_effect = [
            RuntimeError("网络抖动"),
            MagicMock(choices=[MagicMock(message=fake_message)]),
        ]

        result = client.chat([{"role": "user", "content": "hi"}])

        assert result.content == "ok"
        assert client.client.chat.completions.create.call_count == 2
        mock_sleep.assert_called_once_with(1)  # 2 ** 0

    @patch("my_financial_assistant.core.llm.time.sleep")
    def test_chat_raises_after_3_failures(self, mock_sleep, client):
        client.client.chat.completions.create.side_effect = RuntimeError("彻底挂了")

        with pytest.raises(RuntimeError, match="彻底挂了"):
            client.chat([{"role": "user", "content": "hi"}])

        assert client.client.chat.completions.create.call_count == 3
        # 指数退避：sleep(1), sleep(2)，第三次失败直接 raise 不再 sleep
        assert mock_sleep.call_count == 2

    def test_chat_passes_tools(self, client):
        client.client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock())]
        )
        tools = [{"type": "function", "function": {"name": "get_price"}}]

        client.chat([{"role": "user", "content": "查价格"}], tools=tools)

        call_kwargs = client.client.chat.completions.create.call_args.kwargs
        assert call_kwargs["tools"] == tools