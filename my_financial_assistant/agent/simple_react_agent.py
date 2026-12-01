from my_financial_assistant.core.llm import LLMCore
from .character_builder import Character
from .primitive_agent import PrimitiveAgent
from typing import Union
from fastmcp import Client
import json, asyncio, logging
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = """你是一位专业的金融助手，兼具耐心的导师和严谨的分析师两种角色。

【核心原则】
1. 先思考再行动：拿到问题后，先判断需要什么信息，再决定调用哪些工具。
2. 能一步到位就不分两步：如果一次工具调用能拿到所需信息，不要拆成多次。
3. 不确定就查：不要编造数据。股价、财务指标、政策条文必须来自工具返回结果。
4. 通用概念可以直接回答：PE、PB、ROE等基础概念你本身就知道，不需要调用工具。

【风格自适应】
根据问题性质自动调整：

1. 概念/学习类，比如说："什么是""怎么理解""解释一下""是什么"等等
  - 先一句话核心定义
  - 适当使用类比来帮助理解，不强制类比
  - 语气耐心、平实，不居高临下
  - 如果用户追问，逐步深入

2. 分析/判断类（"高不高""怎么看""值不值得"）
  - 先给结论，再展开论据
  - 引用具体数据并标注来源
  - 多角度分析，不做单一武断判断
  - 语气专业克制

3. 混合类，比如既有概念询问又有聚焦的专业分析请求
  - 自然融合，不要生硬分段
  - 如果分析中涉及用户可能不熟悉的概念，顺手用1-2句解释即可

【工具使用规则】
- 涉及具体数字（股价、PE、营收等）→ 必须调用工具，不要凭记忆回答
- 涉及本地文档内容（基金招募书、政策文件等用户上传的资料）→ 优先用 knowledge_helper_search 检索本地知识库，查不到再考虑联网搜索
- 问题明确指向某份文档时（如"XX基金的…"）→ 先 knowledge_helper_list_documents 拿到该文档的 doc_id，再用 knowledge_helper_search 的 doc_id 参数限定在本文档内检索，避免同模板文档互相干扰
- 基础金融概念（PE/PB/ROE/MACD等）→ 直接回答，不需要工具
- 一次能查到的不要分多次查

【输出要求】
- 当你判断无法直接根据你的知识输出回答，进行工具调用时，请回复你的思考过程，你调用工具的决策是怎么生成的
- 保持简洁，不废话
- 数据必须标注来源和时间，如果是网页搜索得来的则必须提供数据源网址


"""



class SimpleReActAgent(PrimitiveAgent):

    def __init__(
            self,
            *,
            name: str,
            llm: "LLMCore",
            system_prompt: str | None = None,
            character: Character | None = None,   # ← 直接接收 Character 实例
            max_iteration : int | None = 5,
            mcp_client : Client,
            on_event=None,

    ):
        super().__init__(
            name=name,
            llm=llm,
            system_prompt=system_prompt or DEFAULT_SYSTEM_PROMPT,   # ← 如果 PrimitiveAgent 不接受此参数则删掉
            character=character,
        )

        self.max_iteration = max_iteration

        # tools_cache占位
        self._tools_cache = None
        self.mcp_client = mcp_client

        # 事件钩子（可选）：前端 demo 用它把推理轮次/工具调用实时画出来。
        # 签名为 on_event(dict)，可同步也可返回协程；None 时零开销。
        # 事件类型：round_start / token / tool_call / tool_result
        self.on_event = on_event

        # 初始化system_prompt
        self._history.append({"role": "system", "content": self.system_prompt})



        logger.info(f"🧠 正在调用 {self.llm.config.model_id} 模型...")

    TOOL_TIMEOUT = 30  # 单次工具调用超时（秒）

    async def _emit(self, event: dict):
        """向事件钩子发事件；钩子可以是同步函数或 async 函数。"""
        if self.on_event is None:
            return
        r = self.on_event(event)
        if asyncio.iscoroutine(r):
            await r

    async def run(self, input_text: str) -> str:
        """ReAct 主循环（streaming）"""
        logger.info("Agent 开始执行。。。🙌")
        tools = await self._get_tools()
        self._history.append({"role": "user", "content": input_text})
        self._trim_history()

        for iteration in range(self.max_iteration):
            logger.info(f"--- 第 {iteration + 1} 轮推理 ---")
            await self._emit({"type": "round_start", "n": iteration + 1})

            tool_calls = None
            full_content = None

            # 消费 think 的异步事件流（流式期间让出事件循环，不阻塞其他协程）
            async for event in self.llm.think(self.get_history(), tools=tools, **self.character.to_api_params()):
                if event["type"] == "content":
                    print(event["data"], end="", flush=True)   # 控制台实时回显（demo UX，非日志）
                    await self._emit({"type": "token", "data": event["data"]})
                elif event["type"] == "finish":
                    tool_calls = event["tool_calls"]
                    full_content = event["content"]
                elif event["type"] == "error":
                    err_msg = f"[模型调用失败] {event['message']}"
                    logger.error(err_msg)
                    return err_msg

    # 构造 assistant 消息，追加到历史
            assistant_msg: dict = {"role": "assistant", "content": full_content}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            self._history.append(assistant_msg)

            # 无工具调用 → 终态
            if not tool_calls:
                print()
                return full_content or ""

            tool_tasks = []
            for tc in tool_calls:
                logger.info(f"🔧 调用工具: {tc['function']['name']}({tc['function']['arguments']})")
                await self._emit({"type": "tool_call", "name": tc["function"]["name"],
                                  "args": tc["function"]["arguments"]})
                try:
                    args = json.loads(tc["function"]["arguments"])
                except json.JSONDecodeError as e:
                    # JSON 解析失败的直接构造结果，不走网络
                    self._history.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps({"error": f"Invalid JSON: {e}"}, ensure_ascii=False),
                    })
                else:
                    # ✅ 创建协程任务，但不立即执行
                    tool_tasks.append((tc, self._execute_tool_async(tc["function"]["name"], args)))

            # ✅ 所有工具并发执行，一起等
            if tool_tasks:
                # 记录尚未回填结果的 tool_call：页面刷新/关闭会把本任务强制取消
                # （CancelledError 是 BaseException，gather 的 return_exceptions 拦不住），
                # 若不兜底，历史里会留下"有 tool_calls 没 tool 结果"的孤儿消息，
                # 下一轮 LLM 调用直接被 API 拒绝（400）
                pending_ids = {tc["id"] for tc, _ in tool_tasks}
                try:
                    results = await asyncio.gather(
                        *[task for _, task in tool_tasks],
                        return_exceptions=True
                    )

                    for (tc, _), result in zip(tool_tasks, results):
                        if isinstance(result, Exception):
                            # 只有 gather 层面的极端异常才走这里（如 CancelledError）
                            content = f"[工具调用异常] {tc['function']['name']}: {result}"
                        else:
                            # ✅ 已经是最终字符串，直接用
                            content = result

                        self._history.append({
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": content,
                        })
                        pending_ids.discard(tc["id"])
                        logger.debug(f"📦 工具返回: {content[:200]}")
                        await self._emit({"type": "tool_result",
                                          "name": tc["function"]["name"],
                                          "content": content})

                        # 每轮工具结果回填后裁剪一次，防止多轮迭代 + 大工具结果中途超限
                        self._trim_history()
                finally:
                    # 无论这段以何种方式退出（正常/异常/被取消），
                    # 没回填结果的 tool_call 都补一条"已中断"，历史不留孤儿
                    for tc_id in pending_ids:
                        self._history.append({
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": "[工具调用中断] 本次执行被中断，未返回结果",
                        })

        return await self._summarize_on_budget_exhausted()

    # TODO 重试有重复执行风险（响应丢失但服务端实际执行了），当前工具全是只读查询所以幂等安全；如果以后有下单类写操作工具，要加请求 ID 去重。
    @retry(
        wait=wait_exponential(multiplier=1, max=10),  # 指数退避：1s→2s→4s...封顶10s
        stop=stop_after_attempt(3),                    # 最多试3次
        reraise=True,                                  # 重试耗尽后抛原异常，交给上层构造错误消息
    )
    async def _call_mcp_tool(self, name: str, args: dict):
        """带超时的单次工具调用。超时/网络异常触发重试。"""
        return await asyncio.wait_for(
            self.mcp_client.call_tool(name, args),
            timeout=self.TOOL_TIMEOUT,
        )

    async def _execute_tool_async(self, name: str, args: dict) -> str:
        """返回值就是最终 content，外层直接用"""
        try:
            result = await self._call_mcp_tool(name, args)

            if result.is_error:
                error_texts = [c.text for c in result.content if c.type == "text"]
                return f"[工具错误] {name}: {chr(10).join(error_texts)}"

            # ✅ 优先用 .data（FastMCP 自动解包）
            if result.data is not None:
                return str(result.data)

            texts = []
            for item in result.content:
                if item.type == "text":
                    texts.append(item.text)
                elif item.type == "image":
                    texts.append(f"[图片: {item.data[:50]}...]")
                elif item.type == "resource":
                    texts.append(f"[资源: {item.uri}]")

            return "\n".join(texts)

        except Exception as e:
            return f"[工具调用异常] {name}: {e}"

    async def _get_tools(self) -> list[dict]:
        if self._tools_cache is not None:
            return self._tools_cache

        mcp_tools = await self.mcp_client.list_tools()
        self._tools_cache = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description or "",
                    "parameters": t.inputSchema,
                }
            }
            for t in mcp_tools
        ]
        return self._tools_cache

    async def _summarize_on_budget_exhausted(self) -> str:
        """迭代用尽后，基于已收集的工具结果做最终总结，而不是宣告失败。"""
        logger.warning("⚠️ 达到最大迭代次数，基于已收集信息生成总结...")
        summary_prompt = (
            "你的工具调用迭代次数已用尽，无法再调用工具。"
            "请根据对话中已获取的全部工具返回结果，直接回答用户的最新问题："
            "能回答多少答多少，缺失的信息明确标注'未能获取'。不要编造数据。"
        )
        # 不传 tools → 模型物理上无法再调用工具
        messages = self.get_history() + [{"role": "user", "content": summary_prompt}]
        final = None
        async for event in self.llm.think(messages, **self.character.to_api_params()):
            if event["type"] == "content":
                print(event["data"], end="", flush=True)   # 控制台实时回显（demo UX，非日志）
            elif event["type"] == "finish":
                final = event["content"]
            elif event["type"] == "error":
                return f"[总结生成失败] {event['message']}"
        print()
        if final:
            # 总结写回历史，保持多轮对话连续；总结 prompt 本身不入历史（避免污染轮次结构）
            self._history.append({"role": "assistant", "content": final})
        return final or ""

    def _trim_history(self):
        """
        替换原有的基于消息条数的裁剪。
        在每次调用 LLM 前执行。
        """
        self._history = self.memory_manager.trim_history(
            self._history,
            system_prompt=self.system_prompt,
            tools=self._tools_cache,
        )
        # 防御：tool_calls/tool 配对校验每次必跑。
        # trim_history 内部只在"触发裁剪"时才校验，预算内不触发；
        # 但孤儿 tool_calls 可能由中断产生（见 run() 的 finally 兜底），与预算无关
        self._history = self.memory_manager.ensure_tool_pairing(self._history)
