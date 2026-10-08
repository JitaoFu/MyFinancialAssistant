from dataclasses import dataclass, fields, asdict
from typing import ClassVar, Iterable


@dataclass
class Character:
    """LLM 调用时的输出控制配置（纯数据，不含构建逻辑）"""
    temperature: float = 0.7
    max_tokens: int | None = None
    top_p: float = 0.9
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop: list[str] | None = None
    response_format: dict | None = None


    def to_api_params(self) -> dict:
        """返回过滤掉 None 值后的干净参数字典"""
        return {k: v for k, v in asdict(self).items() if v is not None}

Character.ALLOWED_KEYS: ClassVar[frozenset[str]] = frozenset(
    f.name for f in fields(Character)
)

class CharacterBuilder:
    """
    Character 的配置工具类
    - 白名单校验
    - 预设模板
    - 链式构建
    """

    # ---------- 预设模板 ----------
    PRESETS: ClassVar[dict[str, dict]] = {
        "creative": {"temperature": 1.0, "top_p": 0.95, "max_tokens": 2048},
        "precise":  {"temperature": 0.2, "top_p": 0.9,  "max_tokens": 1024},
    }

    def __init__(self, **kwargs):
        self._params: dict = {}
        self.update(**kwargs)

    # ---------- 核心方法 ----------
    def update(self, **kwargs) -> "CharacterBuilder":
        """批量设置参数（带校验）"""
        invalid = set(kwargs) - Character.ALLOWED_KEYS
        if invalid:
            raise ValueError(
                f"非法LLM参数: {invalid}\n"
                f"合法参数: {sorted(Character.ALLOWED_KEYS)}"
            )
        self._params.update(kwargs)
        return self  # ← 支持链式调用

    def preset(self, name: str) -> "CharacterBuilder":
        """应用预设模板，后续 update 可覆盖"""
        if name not in self.PRESETS:
            raise ValueError(f"未知预设: {name}，可用: {list(self.PRESETS)}")
        self._params.update(self.PRESETS[name])
        return self

    def build(self) -> Character:
        """构建最终的 Character 实例"""
        return Character(**self._params)

    # ---------- 快捷类方法 ----------
    @classmethod
    def from_preset(cls, name: str, **overrides) -> Character:
        """一步到位：预设 + 覆盖 → Character"""
        return cls().preset(name).update(**overrides).build()

    @classmethod
    def default(cls) -> Character:
        """返回默认配置"""
        return Character()