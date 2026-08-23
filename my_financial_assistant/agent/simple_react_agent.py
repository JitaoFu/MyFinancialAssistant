from my_financial_assistant.core.llm import LLMCore
from .CharacterBuilder import Character
from .memory.token_budget_memory import TokenBudgetMemoryManager
from .primitive_agent import PrimitiveAgent
from my_financial_assistant.agent.prompts.function_calling_template import TOOL_DEFINITIONS
from ..tools.search_tools import query_stock_price
from typing import Union
import json

TOOL_MAP = {
    "query_stock_price": query_stock_price,
}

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
- 基础金融概念（PE/PB/ROE/MACD等）→ 直接回答，不需要工具
- 一次能查到的不要分多次查

【输出要求】
- 当你判断无法直接根据你的知识输出回答，进行工具调用时，请回复你的思考过程，你调用工具的决策是怎么生成的
- 保持简洁，不废话
- 数据必须标注来源和时间


"""

class SimpleReActAgent(PrimitiveAgent):

    def __init__(
            self,
            *,
            name: str,
            llm: "LLMCore",
            system_prompt: str | None = None,
            character: Character | None = None,   # ← 直接接收 Character 实例
            max_iteration : int | None = 3,

    ):
        super().__init__(
            name=name,
            llm=llm,
            system_prompt=system_prompt or DEFAULT_SYSTEM_PROMPT,   # ← 如果 PrimitiveAgent 不接受此参数则删掉
            character=character,
        )

        self.max_iteration = max_iteration

        # 注册工具
        self.tools = TOOL_DEFINITIONS

        self._history.append({"role": "system", "content": self.system_prompt})

        self.memory_manager = TokenBudgetMemoryManager()

        print(f"🧠 正在调用 {self.llm.config.model_id} 模型...")

    def run(self, input_text: str) -> str:
        """ReAct 主循环（streaming）"""
        print("Agent 开始执行。。。🙌")

        self._history.append({"role": "user", "content": input_text})
        self._trim_history()

        for iteration in range(self.max_iteration):
            print(f"\n--- 第 {iteration + 1} 轮推理 ---")

            tool_calls = None
            full_content = None

            # 消费 think 的事件流
            for event in self.llm.think(self.get_history(), tools=self.tools, **self.character.to_api_params()):
                if event["type"] == "content":
                    print(event["data"], end="", flush=True)   # 实时打印文本
                elif event["type"] == "finish":
                    tool_calls = event["tool_calls"]
                    full_content = event["content"]

            # 构造 assistant 消息，追加到历史
            assistant_msg: dict = {"role": "assistant", "content": full_content}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            self._history.append(assistant_msg)

            # 无工具调用 → 终态
            if not tool_calls:
                print()
                return full_content or ""

            # 执行工具，结果追加到历史
            for tc in tool_calls:
                print(f"\n🔧 调用工具: {tc['function']['name']}({tc['function']['arguments']})")
                try:
                    args = json.loads(tc["function"]["arguments"])
                except json.JSONDecodeError as e:
                    result = {"error": f"Invalid JSON: {e}"}
                else:
                    result = self._execute_tool(tc["function"]["name"], args)

                self._history.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps(result, ensure_ascii=False),
                })
                print(f"📦 工具返回: {json.dumps(result, ensure_ascii=False)[:200]}")

        return "达到最大迭代次数，未能得出最终答案。"

    def _execute_tool(self, name: str, arguments: Union[str, dict]) -> str:
        if isinstance(arguments, str):
            try:
                args = json.loads(arguments)
            except json.JSONDecodeError as e:
                return json.dumps({"error": f"Invalid JSON: {e}"}, ensure_ascii=False)
        else:
            args = arguments

        func = TOOL_MAP.get(name)
        if not func:
            return json.dumps({"error": f"Unknown tool: {name}"}, ensure_ascii=False)

        try:
            result = func(**args)
            return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"error": f"{type(e).__name__}: {e}"}, ensure_ascii=False)


    def _trim_history(self):
        """
        替换原有的基于消息条数的裁剪。
        在每次调用 LLM 前执行。
        """
        self._history = self.memory_manager.trim_history(
            self._history,
            system_prompt=self.system_prompt,
            tools=self.tools,
        )