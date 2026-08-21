# my_financial_assistant/core/llm.py
import os
import time
from dataclasses import dataclass

from openai import OpenAI
from dotenv import load_dotenv

from typing import Iterator
# 加载环境变量,一次性操作所以放在这里
# 开发环境加载环境变量
load_dotenv()


@dataclass(frozen=True)
class LLMBaseConfig:
    """LLM 连接配置"""
    api_key: str
    base_url: str
    model_id: str



class LLMCore:
    """大模型调用层：只管'跟模型说话'，不管业务逻辑"""

    def __init__(self):


        self.config = self._parse_api_and_url()

        self.client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
        )
        # model_id 存在 config 里，chat 时再用

    def chat_all_in_once(self, messages: list[dict[str, str]], **chat_config) -> str:
        """
        统一调用入口。
        messages: [{"role": "user", "content": "..."}]
        tools:    OpenAI function calling 格式的工具列表（可选）
        返回:     message 对象，上层取 .content 或 .tool_calls
        """

        try:
            resp = self.client.chat.completions.create(
                model=self.config.model_id,
                messages=messages,
                **{k: v for k, v in chat_config.items()}
            )
            return resp.choices[0].message
        except Exception as e:
            print(f"LLM 调用失败: {e}")



    def think(self, messages: list[dict[str, str]], **chat_config) -> Iterator[str]:
        """
        调用大语言模型进行思考，并返回流式响应。
        这是主要的调用方法，默认使用流式响应以获得更好的用户体验。

        Args:
            messages: 消息列表
            temperature: 温度参数，如果未提供则使用初始化时的值

        Yields:
            str: 流式响应的文本片段
        """
        print(f"🧠 正在调用 {self.config.model_id} 模型...")

        try:
            response = self.client.chat.completions.create(
                model=self.config.model_id,
                messages=messages,
                stream=True,
                **{k: v for k, v in chat_config.items()}
            )

            # 处理流式响应
            print("✅ 大语言模型响应成功:")
            for chunk in response:
                content = chunk.choices[0].delta.content or ""
                if content:
                    print(content, end="", flush=True)
                    yield content
            print()  # 在流式输出结束后换行


        except Exception as e:
            print(f"LLM 调用失败 (第{attempt + 1}次): {e}")
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)  # 指数退避：1s, 2s, 4s


    def _parse_api_and_url(self) -> LLMBaseConfig:
        required = {
            "LLM_API_KEY": "API密钥",
            "LLM_BASE_URL": "API地址",
            "LLM_MODEL_ID": "模型名称",
        }
        values = {}
        missing = []

        for env_name, desc in required.items():
            val = os.getenv(env_name)
            # 设置为none, 空字符, 直接不存在,
            if val is None or not val.strip():       #    判空后再 strip，防止空指针异常
                missing.append(f"{env_name}({desc})")
            else:
                values[env_name] = val.strip()

        if missing:
            raise ValueError(
                f"缺少必要配置: {', '.join(missing)}\n"
                f"请在 .env 文件或环境变量中补全"
            )

        return LLMBaseConfig(
            api_key=values["LLM_API_KEY"],
            base_url=values["LLM_BASE_URL"],
            model_id=values["LLM_MODEL_ID"],
        )