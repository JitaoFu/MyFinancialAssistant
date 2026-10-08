"""Agent基类"""

from abc import ABC, abstractmethod
from typing import Optional
from dataclasses import dataclass, fields, asdict
from .character_builder import Character, CharacterBuilder
from fastmcp import Client
from my_financial_assistant.memory.token_budget_memory import TokenBudgetMemoryManager
#from .message import Message


class PrimitiveAgent(ABC):
    def __init__(
            self,
            *,
            name: str,
            llm: "LLMCore",
            system_prompt: str | None = None,
            character: Character | None = None, # ← 直接接收 Character 实例
            # TODO 要不要换成一个顶层 MemoryManager类
            memory_manager : TokenBudgetMemoryManager | None = None,
    ):
        self.name = name
        self.llm = llm
        self.system_prompt = system_prompt
        self.character = character or CharacterBuilder.default()
        self._history: list[dict[str, str]] = []
        self.memory_manager = TokenBudgetMemoryManager()



    @abstractmethod
    def run(self, input_text: str, **kwargs) -> str:
        """运行Agent"""
        pass

    def get_llm_params(self) -> dict:
        """返回过滤掉None值后的LLM参数字典，供子类直接解包传给LLM"""
        return {k: v for k, v in asdict(self.character).items() if v is not None}

    def add_message(self, message: str):
        """添加消息到历史记录"""
        self._history.append(message)

    def reset(self):
        """清空历史记录"""
        self._history.clear()
        self._history.append({"role": "system", "content": self.system_prompt})

    def get_history(self) -> list[str]:
        """获取历史记录"""
        return self._history.copy()

    def __str__(self) -> str:
        return f"Agent(name={self.name}, model={self.llm.config.model_id})"

    def __repr__(self) -> str:
        return self.__str__()