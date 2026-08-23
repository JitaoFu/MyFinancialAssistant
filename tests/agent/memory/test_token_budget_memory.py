"""test_token_budget_memory.py"""

import pytest
from my_financial_assistant.agent.memory.token_budget_memory import TokenBudgetMemoryManager


@pytest.fixture
def manager():
    """用极小预算强制触发裁剪"""
    mgr = TokenBudgetMemoryManager(
        max_output_tokens=512,
        tokenizer_name="deepseek-ai/DeepSeek-V4-Flash",
    )
    mgr.effective_context = 2000  # 测试用：极小窗口
    return mgr


class TestTokenBudgetTrimming:

    def test_short_history_no_trim(self, manager):
        """全部在预算内 → 不裁剪"""
        history = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello!"},
        ]
        result = manager.trim_history(history)
        assert len(result) == 3

    def test_turn_level_eviction(self, manager):
        """超预算时整轮驱逐，不切断半轮"""
        long = "x" * 800
        history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": long},           # turn 0
            {"role": "assistant", "content": long},      # turn 0
            {"role": "user", "content": "latest"},       # turn 1
            {"role": "assistant", "content": "ok"},      # turn 1
        ]
        result = manager.trim_history(history)
        contents = [m.get("content") for m in result]
        assert "latest" in contents
        assert "ok" in contents
        # 不会出现连续 user（说明没有切断轮次）
        roles = [m["role"] for m in result[1:]]
        for i in range(len(roles) - 1):
            assert not (roles[i] == "user" and roles[i + 1] == "user")

    def test_tool_pairing_intact(self, manager):
        """裁剪后 tool 配对完整"""
        tc = [{"id": "tc_1", "function": {"name": "search", "arguments": "{}"}}]
        history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": "old answer"},
            {"role": "user", "content": "search"},
            {"role": "assistant", "content": None, "tool_calls": tc},
            {"role": "tool", "tool_call_id": "tc_1", "content": "result"},
            {"role": "assistant", "content": "done"},
        ]
        result = manager.trim_history(history)
        has_tc = any(m.get("tool_calls") for m in result)
        has_tool = any(m["role"] == "tool" for m in result)
        assert has_tc == has_tool, "tool 配对不完整"

    def test_count_includes_keys(self, manager):
        """确认键名被计入（修正前的 bug）"""
        msg_with_keys = {"role": "assistant", "content": "hi"}
        msg_plain_text_only = "hi"
        full = manager.count_message_tokens(msg_with_keys)
        plain = manager._count_text_tokens(msg_plain_text_only)
        assert full > plain, "键名/格式未被计入"

    def test_system_always_preserved(self, manager):
        """system 消息永远保留"""
        history = [
            {"role": "system", "content": "important instructions"},
            {"role": "user", "content": "x" * 5000},
            {"role": "assistant", "content": "x" * 5000},
            {"role": "user", "content": "latest"},
            {"role": "assistant", "content": "ok"},
        ]
        result = manager.trim_history(history)
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "important instructions"