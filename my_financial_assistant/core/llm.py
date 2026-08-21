# my_financial_assistant/core/llm.py
import os
import time
from dataclasses import dataclass

from openai import OpenAI
from dotenv import load_dotenv

# 加载环境变量,一次性操作所以放在这里
# 开发环境加载环境变量
load_dotenv()


@dataclass(frozen=True)
class LLMBaseConfig:
    """LLM 连接配置"""
    api_key: str
    base_url: str
    model_id: str


class LLMClient:
    """大模型调用层：只管'跟模型说话'，不管业务逻辑"""

    def __init__(self):


        self.config = self.parse_api_and_url()

        self.client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
        )
        # model_id 存在 config 里，chat 时再用

    def chat(self, messages: list[dict], tools: list[dict] | None = None):
        """
        统一调用入口。
        messages: [{"role": "user", "content": "..."}]
        tools:    OpenAI function calling 格式的工具列表（可选）
        返回:     message 对象，上层取 .content 或 .tool_calls
        """
        for attempt in range(3):
            try:
                resp = self.client.chat.completions.create(
                    model=self.config.model_id,
                    messages=messages,
                    tools=tools,
                    temperature=0,  # 金融分析要确定性，别让它自由发挥
                )
                return resp.choices[0].message
            except Exception as e:
                print(f"LLM 调用失败 (第{attempt + 1}次): {e}")
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)  # 指数退避：1s, 2s, 4s

    def parse_api_and_url(self) -> LLMBaseConfig:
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