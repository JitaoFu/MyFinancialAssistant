# tests/core/test_llm_think_async.py
"""think() 异步流式 + chat_all_in_once 异常传播的回归测试。

无 pytest-asyncio 依赖：用 asyncio.run 在同步用例里驱动异步生成器。
"""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from my_financial_assistant.core.llm import LLMCore, LLMBaseConfig


def _bare_llm():
    """绕过 __init__，手工装配 config 与两个客户端。"""
    llm = LLMCore.__new__(LLMCore)
    llm.config = LLMBaseConfig(api_key="sk-test", base_url="https://x/v1", model_id="m")
    llm.client = MagicMock()
    llm.async_client = MagicMock()
    return llm


class FakeStream:
    """模拟 AsyncOpenAI 的流式响应：可 async for 的 chunk 序列。"""

    def __init__(self, chunks):
        self._chunks = chunks

    def __aiter__(self):
        async def gen():
            for c in self._chunks:
                yield c
        return gen()


def _chunk(content=None, finish=None, tc_deltas=None):
    delta = MagicMock()
    delta.content = content
    delta.tool_calls = tc_deltas
    choice = MagicMock()
    choice.delta = delta
    choice.finish_reason = finish
    chunk = MagicMock()
    chunk.choices = [choice]
    return chunk


def _tc_delta(idx, tc_id=None, name=None, arguments=None):
    d = MagicMock()
    d.index = idx
    d.id = tc_id
    if name is None and arguments is None:
        d.function = None
    else:
        d.function = MagicMock()
        d.function.name = name
        d.function.arguments = arguments
    return d


def _collect(llm, **kwargs):
    async def run():
        return [e async for e in llm.think([{"role": "user", "content": "hi"}], **kwargs)]
    return asyncio.run(run())


class TestThinkAsync:
    def test_streams_content_then_finish(self):
        llm = _bare_llm()
        llm.async_client.chat.completions.create = AsyncMock(return_value=FakeStream([
            _chunk(content="你好"),
            _chunk(content="，世界", finish="stop"),
        ]))

        events = _collect(llm)

        assert [e["type"] for e in events] == ["content", "content", "finish"]
        assert events[0]["data"] == "你好"
        assert events[-1]["content"] == "你好，世界"
        assert events[-1]["tool_calls"] is None
        assert events[-1]["finish_reason"] == "stop"

    def test_assembles_tool_calls_from_deltas(self):
        """tool_calls 是流式碎片，必须按 index 正确拼回完整 JSON 参数。"""
        llm = _bare_llm()
        llm.async_client.chat.completions.create = AsyncMock(return_value=FakeStream([
            _chunk(tc_deltas=[_tc_delta(0, tc_id="call_1", name="get_", arguments='{"q"')]),
            _chunk(tc_deltas=[_tc_delta(0, name="quote", arguments=": 1}")]),
            _chunk(finish="tool_calls"),
        ]))

        events = _collect(llm, tools=[{"type": "function"}])

        finish = events[-1]
        assert finish["type"] == "finish"
        assert finish["tool_calls"] == [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_quote", "arguments": '{"q": 1}'},
        }]

    def test_create_failure_yields_error_event(self):
        llm = _bare_llm()
        llm.async_client.chat.completions.create = AsyncMock(side_effect=RuntimeError("boom"))

        events = _collect(llm)

        assert events == [{"type": "error", "message": "boom"}]

    def test_empty_tools_not_passed_to_api(self):
        """tools=None / [] 时不得传 tools 参数（API 会报错）。"""
        llm = _bare_llm()
        create = AsyncMock(return_value=FakeStream([_chunk(finish="stop")]))
        llm.async_client.chat.completions.create = create

        _collect(llm, tools=None)

        assert "tools" not in create.call_args.kwargs


class TestChatAllInOnce:
    def test_api_error_propagates(self):
        """回归：旧实现吞掉异常返回 None，调用方拿到 None 会炸；现在必须抛出。"""
        llm = _bare_llm()
        llm.client.chat.completions.create.side_effect = RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            llm.chat_all_in_once([{"role": "user", "content": "hi"}])


class TestInitDualClients:
    @patch("my_financial_assistant.core.llm.AsyncOpenAI")
    @patch("my_financial_assistant.core.llm.OpenAI")
    def test_init_creates_sync_and_async_clients(self, mock_openai, mock_async, monkeypatch):
        monkeypatch.setenv("LLM_API_KEY", "sk-test-key")
        monkeypatch.setenv("LLM_BASE_URL", "https://api.example.com/v1")
        monkeypatch.setenv("LLM_MODEL_ID", "deepseek-chat")

        LLMCore()

        expected = {"api_key": "sk-test-key", "base_url": "https://api.example.com/v1"}
        mock_openai.assert_called_once_with(**expected)
        mock_async.assert_called_once_with(**expected)
