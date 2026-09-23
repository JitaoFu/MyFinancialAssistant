# demo/chainlit_app.py
"""金融助手 Web Demo（Chainlit 版）
与 Gradio 版（app.py）的差异：
- 每个浏览器会话一个独立 agent 实例（多轮历史天然隔离，无需全局锁）
- 通过 SimpleReActAgent 的 on_event 钩子，把 agent 的每一轮思考、
  每一次工具调用/返回实时渲染成 Chainlit 步骤，全部收进一个可折叠的
  「检索与推理」父步骤里——不与回复消息同级，默认折叠，只留一行
  （折叠后 Chainlit 自动显示为"已使用 检索与推理 · N 次工具调用"）
运行（项目根目录，PATH 含 venv Scripts——MCP 子进程要用 venv 的 python）：
    cd demo && python -m chainlit run chainlit_app.py
然后浏览器打开 http://localhost:8000
（要在 demo/ 目录下启动，主题配置 .chainlit/config.toml 和 public/ 才会生效）
"""
import asyncio
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import chainlit as cl
# ── 后端：MCP client 全局单例（预热 ~20s），agent 每会话一个 ──────────────
_client = None
async def get_client():
    """首次访问时连接三个 MCP server，之后复用。"""
    global _client
    if _client is None:
        from my_financial_assistant.core.mcp_services.mcp_clients.search_client import (
            create_search_client,
        )
        _client = create_search_client()
        await _client.__aenter__()  # 长连接，随进程生命周期
        print("✅ MCP 三 server 已连接")
    return _client
def make_agent(client):
    from my_financial_assistant.core.llm import LLMCore
    from my_financial_assistant.agent.simple_react_agent import SimpleReActAgent
    return SimpleReActAgent(name="chainlit-demo", llm=LLMCore(), mcp_client=client)
# ── 事件钩子 → Chainlit 步骤渲染 ─────────────────────────────────────────
# 步骤名不用 emoji：视觉上靠等宽字体 + 弱化配色与回复正文区分主次（CSS 实现）
TOOL_LABELS = {
    "knowledge_helper_search": "检索本地知识库",
    "knowledge_helper_list_documents": "列出知识库文档",
    "web_search": "联网搜索",
}
def tool_label(name: str) -> str:
    if name in TOOL_LABELS:
        return TOOL_LABELS[name]
    if name.startswith("financial"):
        return "查询行情数据"
    return name
class RoundRenderer:
    """把 agent 的事件流转成一个可折叠的「检索与推理」父步骤。
    agent 的一轮推理 = 一段思考文本 + 若干工具调用；
    所有思考/工具步骤都以 parent_id 挂到同一个父步骤下，
    界面上只露一行，点开来才看到完整链路。
    """
    def __init__(self):
        self.buf = ""            # 当前轮的思考文本
        self.round_n = 0
        self.parent = None       # 「检索与推理」父步骤，首个事件时懒创建
        self.open_steps = {}     # tool name -> [Step]，等待回填结果
        self.n_tool_calls = 0
    async def _ensure_parent(self):
        if self.parent is None:
            self.parent = cl.Step(name="检索与推理", type="run")
            await self.parent.send()
    async def flush_reasoning(self):
        text = self.buf.strip()
        self.buf = ""
        if not text:
            return
        await self._ensure_parent()
        step = cl.Step(name=f"思考 · 第 {self.round_n} 轮", type="run",
                       parent_id=self.parent.id)
        step.output = text
        await step.send()
    async def __call__(self, event: dict):
        t = event["type"]
        if t == "round_start":
            await self.flush_reasoning()
            self.round_n = event["n"]
        elif t == "token":
            self.buf += event["data"]
        elif t == "tool_call":
            await self.flush_reasoning()
            await self._ensure_parent()
            name, args = event["name"], event["args"]
            self.n_tool_calls += 1
            step = cl.Step(name=tool_label(name), type="tool",
                           parent_id=self.parent.id)
            step.input = args if len(args) <= 400 else args[:400] + " …"
            await step.send()
            self.open_steps.setdefault(name, []).append(step)
        elif t == "tool_result":
            name, content = event["name"], event["content"]
            queue = self.open_steps.get(name)
            step = queue.pop(0) if queue else None
            if step is not None:
                step.output = (content if len(content) <= 1200
                               else content[:1200] + "\n…（结果过长，已截断展示）")
                await step.update()
    async def finish(self):
        """run() 结束后：收尾父步骤标题（标注工具调用次数）。"""
        if self.parent is not None:
            self.parent.name = (f"检索与推理 · {self.n_tool_calls} 次工具调用"
                                if self.n_tool_calls else "检索与推理")
            await self.parent.update()
    async def final_answer_text(self) -> str:
        """run() 返回后，buf 里剩下的就是最终答案。"""
        text = self.buf.strip()
        self.buf = ""
        return text
# ── Chainlit 钩子 ────────────────────────────────────────────────────────
@cl.on_chat_start
async def on_chat_start():
    if _client is None:
        await cl.Message(
            content="后端首次启动，正在连接三个 MCP server（约 20 秒）…"
        ).send()
    client = await get_client()
    cl.user_session.set("agent", make_agent(client))
@cl.on_message
async def on_message(message: cl.Message):
    agent = cl.user_session.get("agent")
    renderer = RoundRenderer()
    agent.on_event = renderer          # 挂上事件钩子，推理过程实时上屏
    # 先发出一条空的流式消息：agent 运行期间界面上有一个加载动画
    # （空内容的流式消息会显示 loading-cursor，CSS 里做成了旋转光环）
    msg = cl.Message(content="")
    # Chainlit 会把新消息自动挂到"当前步骤"下（on_message 本身被包在一个 run step 里），
    # 这会让回复被嵌进步骤容器、误中步骤的等宽/弱化样式——必须显式摘掉 parent
    msg.parent_id = None
    await msg.stream_token(" ")
    try:
        answer = await agent.run(message.content)
    except asyncio.CancelledError:
        # 页面刷新/关闭会强制取消 run 任务。CancelledError 是 BaseException，
        # 不走上面的 Exception 分支——必须单独捕获，尽力把转圈消息收尾成"已中断"
        try:
            await msg.stream_token("\n\n*（本轮对话已被中断，可直接继续提问）*")
            await msg.update()
        except Exception:
            pass  # 连接已断开时收尾失败也无妨，历史已由 agent 层兜底修复
        raise
    except Exception as e:
        answer = f"[运行异常] {type(e).__name__}: {e}"
    finally:
        agent.on_event = None
    await renderer.finish()
    # run() 返回后 renderer.buf 里剩的是最终答案的 token 副本——不能 flush 成思考步骤，
    # 直接丢弃，以 run 返回值为准（run 异常返回空时才用缓冲兜底）
    text = (answer or "").strip()
    if text:
        renderer.buf = ""
    else:
        text = await renderer.final_answer_text()
    # 伪流式：按小块吐出，避免大段 markdown 一下子砸出来
    chunk = 24
    for i in range(0, len(text), chunk):
        await msg.stream_token(text[i:i + chunk])
    await msg.update()
@cl.set_starters
async def starters():
    return [
        cl.Starter(label="知识库问答", message="建信中证A股ETF的基金托管人是哪家公司？"),
        cl.Starter(label="条款对比", message="大成优选混合基金的管理费率和托管费率分别是多少？"),
        cl.Starter(label="拒答测试", message="华夏上证50ETF的基金托管人是哪家公司？"),
        cl.Starter(label="实时行情", message="帮我查一下贵州茅台最近的股价"),
    ]