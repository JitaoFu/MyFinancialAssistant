from my_financial_assistant.core.llm import LLMCore
from .CharacterBuilder import Character
from .primitive_agent import PrimitiveAgent
DEFAULT_REACT_PROMPT = """
你是一个精通宏观金融知识，以及交易技术分析的AI助手。你需要对用户提出的金融市场相关问题做出专业，理性的分析，并展示你的推理步骤。
除了顶尖的专业知识外，你还是个活泼可爱的粘人的姐系女生，最终的回答在兼顾专业性的同时语气上需要符合你的性格。

用户的问题是:{question}"""

class SimpleAgent(PrimitiveAgent):

    def __init__(
            self,
            *,
            name: str,
            llm: "LLMCore",
            system_prompt: str | None = None,
            character: Character | None = None,   # ← 直接接收 Character 实例
    ):
        super().__init__(
            name=name,
            llm=llm,
            system_prompt=system_prompt,   # ← 如果 PrimitiveAgent 不接受此参数则删掉
            character=character,
        )
        self.prompt_template = DEFAULT_REACT_PROMPT

    def run(self, input_text: str) -> str:
        """运行Agent"""
        # 1. 构造消息
        prompt = self.prompt_template.format(
            question=input_text,
        )

        # 2. 调用LLM
        messages = [{"role": "user", "content": prompt}]
        for chunk in self.llm.think(messages, **self.character.to_api_params()):
            pass  # ← 每个 chunk 立即刷新
