"""回归测试：工具执行被中断时，对话历史不得留下"孤儿 tool_calls"。

背景（2026-09-23 线上事故）：
页面刷新/关闭会取消 run 任务（CancelledError 是 BaseException，
gather(return_exceptions=True) 拦不住），assistant 的 tool_calls 消息已入历史
但 tool 结果没回填 → 下一轮 LLM 调用被 DeepSeek 以 400 拒绝 →
前端一直转圈，整个会话报废。

修复：run() 的 finally 兜底补"已中断"tool 消息 + 配对校验每次必跑。
本测试用 stub 复现该场景，验证修复有效。
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from my_financial_assistant.agent.simple_react_agent import SimpleReActAgent


class _StubLLMConfig:
    model_id = "stub-model"


class StubLLM:
    """第一次调用返回工具调用请求，之后返回纯文本答案。"""
    config = _StubLLMConfig()

    def __init__(self):
        self.calls = 0

    async def think(self, history, tools=None, **kwargs):
        self.calls += 1
        if self.calls == 1:
            yield {"type": "finish", "content": "我去查一下", "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "fake_tool", "arguments": "{}"}},
            ]}
        else:
            yield {"type": "finish", "content": "最终答案", "tool_calls": None}


class StubCharacter:
    def to_api_params(self):
        return {}


class StubMCPClient:
    """call_tool 永远挂起，等着被取消（模拟长耗时工具执行期间页面被刷新）。"""
    async def list_tools(self):
        return []

    async def call_tool(self, name, args):
        await asyncio.sleep(3600)


def _orphan_call_ids(agent) -> set:
    call_ids = {
        tc["id"]
        for m in agent._history
        if m["role"] == "assistant" and m.get("tool_calls")
        for tc in m["tool_calls"]
    }
    result_ids = {m["tool_call_id"] for m in agent._history if m["role"] == "tool"}
    return call_ids - result_ids


def test_interrupted_tool_call_leaves_no_orphan():
    agent = SimpleReActAgent(
        name="t", llm=StubLLM(), character=StubCharacter(),
        mcp_client=StubMCPClient(),
    )

    async def scenario():
        # 第一次 run：工具执行期间强制取消（模拟刷新页面）
        task = asyncio.create_task(agent.run("拉200日K线做技术分析"))
        await asyncio.sleep(1)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

        # 断言一：历史中没有孤儿 tool_calls
        assert not _orphan_call_ids(agent), "历史里留下孤儿 tool_calls，修复无效"

        # 断言二：同一会话下一条消息能正常跑完（修复前会 400 卡死）
        answer = await agent.run("继续")
        assert answer == "最终答案"

    asyncio.run(scenario())


if __name__ == "__main__":
    test_interrupted_tool_call_leaves_no_orphan()
    print("✅ 中断场景回归测试通过：无孤儿 tool_calls，会话可继续")
