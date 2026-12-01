# my_financial_assistant/core/llm.py
import os
import logging
from dataclasses import dataclass

from openai import OpenAI, AsyncOpenAI
from dotenv import load_dotenv

# 加载环境变量,一次性操作所以放在这里
# 开发环境加载环境变量
load_dotenv()

logger = logging.getLogger(__name__)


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

        # 同步客户端：离线脚本 / 评测裁判等非事件循环场景使用
        self.client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
        )
        # 异步客户端：agent 运行时专用。
        # 流式生成期间协程让出事件循环，不阻塞同进程的其他会话与心跳
        self.async_client = AsyncOpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
        )
        # model_id 存在 config 里，chat 时再用

    def chat_all_in_once(self, messages: list[dict[str, str]], **chat_config) -> str:
        """
        统一调用入口（同步版，供离线脚本 / 评测裁判使用；事件循环内请用 think）。
        messages: [{"role": "user", "content": "..."}]
        tools:    OpenAI function calling 格式的工具列表（可选）
        返回:     message 对象，上层取 .content 或 .tool_calls
        异常:     直接抛给调用方处理（不再吞掉返回 None；评测裁判自带兜底分支）
        """
        logger.info(f"🧠 正在调用 {self.config.model_id} 模型...")

        resp = self.client.chat.completions.create(
            model=self.config.model_id,
            messages=messages,
            **{k: v for k, v in chat_config.items()}
        )
        return resp.choices[0].message



    async def think(self, messages: list[dict], *, tools: list[dict] | None = None, **chat_config):
        """
        通用流式LLM调用（异步生成器）。无论是否使用工具，接口完全一致。

        异步的原因：同步生成器在事件循环里消费时，整个流式期间都会阻塞
        asyncio 事件循环（其他会话、WebSocket 心跳全部冻结）；
        换成 AsyncOpenAI 后，等待网络 chunk 时协程挂起、事件循环可服务其他任务。

        Yields:
            {"type": "content", "data": str}          → 文本增量
            {"type": "finish", "content": str|None,    → 流结束
             "tool_calls": list|None,                  ← 无工具时为 None
             "finish_reason": str}
        """

        # ✅ 只在 tools 非空时才传入，避免 API 报错
        kwargs = dict(
            model=self.config.model_id,
            messages=messages,
            stream=True,
            **chat_config,
        )
        if tools:
            kwargs["tools"] = tools

        try:
            response = await self.async_client.chat.completions.create(**kwargs)
        except Exception as e:
            # ✅ 异常不再吞掉，yield 出去让调用方决定怎么处理
            yield {"type": "error", "message": str(e)}
            return

        content_parts: list[str] = []
        tool_calls_map: dict[int, dict] = {}
        finish_reason = "stop"

        async for chunk in response:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            # ── 文本增量 ──
            if delta.content:
                content_parts.append(delta.content)
                yield {"type": "content", "data": delta.content}

            # ── tool_calls 增量拼接（有则拼，无则跳过）──
            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tool_calls_map:
                        tool_calls_map[idx] = {"id": "", "name": "", "arguments": ""}
                    entry = tool_calls_map[idx]
                    if tc_delta.id:
                        entry["id"] = tc_delta.id
                    if tc_delta.function:
                        if tc_delta.function.name:
                            entry["name"] += tc_delta.function.name
                        if tc_delta.function.arguments:
                            entry["arguments"] += tc_delta.function.arguments

            if chunk.choices[0].finish_reason:
                finish_reason = chunk.choices[0].finish_reason

        # ── 统一结束事件 ──
        yield {
            "type": "finish",
            "content": "".join(content_parts) or None,
            "tool_calls": [
                {
                    "id": v["id"],
                    "type": "function",
                    "function": {"name": v["name"], "arguments": v["arguments"]},
                }
                for _, v in sorted(tool_calls_map.items())
            ] if tool_calls_map else None,   # ✅ 无工具调用时就是 None
            "finish_reason": finish_reason,
        }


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
