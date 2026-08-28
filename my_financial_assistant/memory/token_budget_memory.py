"""
token_budget_memory.py
Token-budget + Turn-aware 短期记忆管理器
适配模型: DeepSeek V4 Flash (1M context)
"""

import json
import logging
from typing import Any, Optional, List

logger = logging.getLogger(__name__)


class TokenBudgetMemoryManager:
    """
    基于 token 预算的短期记忆裁剪器。

    核心原则:
      1. 以完整序列化 JSON 做 tokenize → 键名、值、语法符号全部计入
      2. 以完整轮次（turn）为最小驱逐单位 → 不产生语义残缺
      3. tool_calls / tool results 配对完整性校验
      4. SAFETY_MARGIN 兜底服务端模板标记等不可控开销
    """

    # ── 模型配置 ──────────────────────────────────
    MODEL_CONTEXT_WINDOW = 1_000_000      # DeepSeek V4 Flash 物理上限
    EFFECTIVE_CONTEXT    = 256_000        # 生产建议软上限（可按需调整）
    DEFAULT_MAX_OUTPUT   = 8192
    SAFETY_MARGIN        = 512            # 兜底：服务端特殊标记、tokenizer 偏差等

    def __init__(
            self,
            max_output_tokens: int = DEFAULT_MAX_OUTPUT,
            effective_context: int | None = None,
            tokenizer_name: str = "deepseek-ai/DeepSeek-V4-Flash",
    ):
        self.max_output_tokens = max_output_tokens
        self.effective_context = effective_context or self.EFFECTIVE_CONTEXT
        self._tokenizer = self._load_tokenizer(tokenizer_name)

    # ══════════════════════════════════════════════
    #  Tokenizer
    # ══════════════════════════════════════════════

    @staticmethod
    def _load_tokenizer(name: str):
        """优先加载官方 tokenizer，失败则回退 tiktoken"""
        try:
            from transformers import AutoTokenizer
            # TODO 开发阶段因为网络原因加上了local_files_only=True
            tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True, local_files_only=True)
            logger.info(f"✅ 加载官方 tokenizer: {name}")
            return tok
        except Exception as e:
            logger.warning(f"⚠️ 官方 tokenizer 不可用 ({e})，回退 tiktoken")

        try:
            import tiktoken
            enc = tiktoken.get_encoding("cl100k_base")
            logger.info("ℹ️ 使用 tiktoken cl100k_base（近似）")
            return enc
        except ImportError:
            raise ImportError("需要安装其一: pip install transformers / tiktoken")

    # ══════════════════════════════════════════════
    #  Token 计数
    # ══════════════════════════════════════════════

    def _count_text_tokens(self, text: str) -> int:
        """底层计数：兼容 transformers / tiktoken"""
        if not text:
            return 0
        try:
            # transformers
            return len(self._tokenizer.encode(text, add_special_tokens=False))
        except AttributeError:
            # tiktoken
            return len(self._tokenizer.encode(text))

    @staticmethod
    def _serialize_message(message: dict[str, Any]) -> str:
        """
        将消息序列化为与 API 请求体一致的 JSON。
        键名、值、JSON 语法符号全部保留 → 一次 tokenize 即得到真实开销。
        """
        out: dict[str, Any] = {"role": message["role"]}

        content = message.get("content")
        if content is not None:
            out["content"] = content

        tool_calls = message.get("tool_calls")
        if tool_calls:
            out["tool_calls"] = [
                {
                    "id": tc["id"],
                    "type": tc.get("type", "function"),
                    "function": {
                        "name": tc["function"]["name"],
                        "arguments": tc["function"]["arguments"],
                    },
                }
                for tc in tool_calls
            ]

        tool_call_id = message.get("tool_call_id")
        if tool_call_id:
            out["tool_call_id"] = tool_call_id

        return json.dumps(out, ensure_ascii=False)

    def count_message_tokens(self, message: dict[str, Any]) -> int:
        """
        单条消息的 token 数。
        完整序列化 → 一次 tokenize，不额外加任何 overhead。
        """
        return self._count_text_tokens(self._serialize_message(message))

    def count_non_history_tokens(
            self,
            system_prompt: str = "",
            tools: Optional[list[dict]] = None
    ) -> int:
        """system prompt + tool definitions 占用的 token"""
        tokens = 0
        if system_prompt:
            tokens += self.count_message_tokens(
                {"role": "system", "content": system_prompt}
            )
        if tools:
            for tool in tools:
                tokens += self._count_text_tokens(
                    json.dumps(tool, ensure_ascii=False)
                )
        return tokens

    # ══════════════════════════════════════════════
    #  轮次分割
    # ══════════════════════════════════════════════

    @staticmethod
    def split_into_turns(
            messages: List[dict[str, Any]],
    ) -> List[List[dict[str, Any]]]:
        """
        按 user 消息为界切分轮次。
        一个轮次 = [user, assistant?, tool_calls?, tool*, assistant?, ...]
        """
        turns: List[List[dict[str, Any]]] = []
        current: List[dict[str, Any]] = []

        for msg in messages:
            if msg["role"] == "user" and current:
                turns.append(current)
                current = []
            current.append(msg)

        if current:
            turns.append(current)

        return turns

    # ══════════════════════════════════════════════
    #  ⭐ 核心裁剪
    # ══════════════════════════════════════════════

    def trim_history(
            self,
            history: List[dict[str, Any]],
            system_prompt: str = "",
            tools: Optional[List[dict]] = None,
    ) -> List[dict[str, Any]]:
        """
        Token-budget 裁剪。

        保证:
          - system 消息永远保留
          - 以完整轮次为最小驱逐单位（从最旧轮开始丢弃）
          - tool 配对完整性
          - 总 token ≤ effective_context - max_output - safety_margin
        """
        if not history:
            return history

        # ── 1. 计算可用预算 ──
        budget = (
                self.effective_context
                - self.max_output_tokens
                - self.SAFETY_MARGIN
                - self.count_non_history_tokens(system_prompt, tools)
        )

        # ── 2. 分离 system 和对话体 ──
        if history[0]["role"] == "system":
            system_msg = history[0]
            rest = history[1:]
        else:
            system_msg = None
            rest = list(history)

        # ── 3. 快速路径：全部在预算内 → 不裁剪 ──
        total_tokens = sum(self.count_message_tokens(m) for m in rest)
        if total_tokens <= budget:
            return history

        # ── 4. 按轮次从新到旧累加，直到超预算 ──
        turns = self.split_into_turns(rest)
        selected: List[List[dict[str, Any]]] = []
        used = 0

        for turn in reversed(turns):
            turn_tokens = sum(self.count_message_tokens(m) for m in turn)
            if used + turn_tokens > budget:
                logger.debug(
                    f"✂️ 停止: 下一轮 {turn_tokens} tok, 已用 {used}, 预算 {budget}"
                )
                break
            selected.insert(0, turn)
            used += turn_tokens

        trimmed_rest = [m for turn in selected for m in turn]

        # ── 5. 防御性校验：tool 配对 ──
        trimmed_rest = self._ensure_tool_pairing(trimmed_rest)

        # ── 6. 重建 ──
        result = ([system_msg] + trimmed_rest) if system_msg else trimmed_rest

        logger.info(
            f"📊 裁剪: {len(history)}→{len(result)} 条, "
            f"{total_tokens}→{used} tok (预算 {budget})"
        )
        return result

    # ══════════════════════════════════════════════
    #  Tool 配对校验
    # ══════════════════════════════════════════════

    @staticmethod
    def _ensure_tool_pairing(
            messages: List[dict[str, Any]],
    ) -> List[dict[str, Any]]:
        """
        确保裁剪后不出现:
          - 有 tool_calls 但没有对应 tool result 的 assistant 消息
          - 有 tool result 但没有对应 tool_calls 的 tool 消息
        """
        # 收集所有 tool_call ids（assistant 侧）
        call_ids: set = set()
        for msg in messages:
            if msg["role"] == "assistant" and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    call_ids.add(tc["id"])

        # 收集所有已响应的 tool ids（tool 侧）
        result_ids = {
            msg["tool_call_id"] for msg in messages if msg["role"] == "tool"
        }

        orphaned_calls = call_ids - result_ids
        orphaned_results = result_ids - call_ids

        if orphaned_calls:
            logger.warning(f"⚠️ 孤立 tool_calls: {orphaned_calls}，移除")
            messages = [
                m for m in messages
                if not (
                        m["role"] == "assistant"
                        and m.get("tool_calls")
                        and all(tc["id"] in orphaned_calls for tc in m["tool_calls"])
                )
            ]

        if orphaned_results:
            logger.warning(f"⚠️ 孤立 tool results: {orphaned_results}，移除")
            messages = [
                m for m in messages
                if not (
                        m["role"] == "tool"
                        and m.get("tool_call_id") in orphaned_results
                )
            ]

        return messages