# tests/agent/memory/test_tool_pairing.py
"""ensure_tool_pairing（公开 API）的回归测试。

背景：该方法原为私有 _ensure_tool_pairing，但 SimpleReActAgent 需要在
每次调用 LLM 前做防御性校验（孤儿 tool_calls 可能由中断产生，与裁剪无关），
跨类调私有方法是职责边界漏洞，故公开化。这里钉死其行为契约。
"""
from my_financial_assistant.memory.token_budget_memory import TokenBudgetMemoryManager


def _assistant_with_calls(ids):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": i, "type": "function", "function": {"name": "f", "arguments": "{}"}}
            for i in ids
        ],
    }


def _tool_result(call_id):
    return {"role": "tool", "tool_call_id": call_id, "content": "ok"}


class TestEnsureToolPairing:
    def test_fully_orphaned_assistant_message_removed(self):
        """有 tool_calls 但完全没有对应 tool result → 整条 assistant 消息移除。"""
        msgs = [_assistant_with_calls(["x"])]
        assert TokenBudgetMemoryManager.ensure_tool_pairing(msgs) == []

    def test_orphan_tool_result_removed(self):
        """有 tool result 但找不到对应 tool_calls → 该 result 移除。"""
        user = {"role": "user", "content": "hi"}
        msgs = [user, _tool_result("ghost")]
        assert TokenBudgetMemoryManager.ensure_tool_pairing(msgs) == [user]

    def test_paired_messages_untouched(self):
        """配对完整的历史原样保留。"""
        msgs = [_assistant_with_calls(["a"]), _tool_result("a")]
        assert TokenBudgetMemoryManager.ensure_tool_pairing(msgs) == msgs

    def test_partially_paired_assistant_kept(self):
        """一条 assistant 里部分 tool_calls 有结果：保守保留整条消息
        （运行期孤儿由 agent 的 finally 兜底回填，不会以半残形式出现）。"""
        msgs = [_assistant_with_calls(["a", "b"]), _tool_result("a")]
        assert TokenBudgetMemoryManager.ensure_tool_pairing(msgs) == msgs
