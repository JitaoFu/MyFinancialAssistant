# 金析 · MyFinancialAssistant

> 面向金融场景的 AI Agent：自主实现 ReAct 运行时 + MCP 工具微服务层 + 评测驱动的 RAG 知识库。
> 能聊行情、能读基金招募书、知道什么时候该说"不知道"。



![对话演示：伦敦金行情分析](docs/images/demo.png)

## ✨ 能力一览

| 能力 | 示例 |
|---|---|
| 📄 本地知识库问答（RAG） | "建信中证A股ETF的基金托管人是哪家公司？" → 定位招募书原文回答，附出处 |
| 📈 行情与数据分析 | A股/港股/美股报价与 K 线、金银外汇、中美国债收益率、宏观数据 |
| 🔍 联网搜索兜底 | 知识库之外的实时信息 |
| 🛡️ 拒答能力 | 答案不在库里时明确拒答，不张冠李戴（评测 8/8） |

## 🏗️ 架构

```
┌─────────────────────────────────────────────────────┐
│  Chainlit Web 前端（双主题，推理过程实时可视化）        │
└──────────────────────┬──────────────────────────────┘
┌──────────────────────▼──────────────────────────────┐
│  ReAct Agent 运行时                                   │
│  · 推理循环（迭代上限 + 预算耗尽自动总结）               │
│  · 工具并发调度（asyncio 并行 + 超时 + 指数退避重试）     │
│  · Token 预算记忆管理（轮次驱逐 + tool_calls 配对校验）  │
└──────────────────────┬──────────────────────────────┘
              MCP 协议（stdio，进程隔离）
┌─────────────┬─────────────────┬─────────────────────┐
│ search_     │ financial_data_ │ knowledge_          │
│ helper      │ helper          │ helper              │
│ 联网搜索     │ 行情数据         │ 本地知识库 RAG        │
│ (SerpAPI)   │ (腾讯/akshare)   │ (Qdrant+BM25+rerank)│
└─────────────┴─────────────────┴─────────────────────┘
```

## 📊 评测成绩（评测驱动开发，全部可复现）

以 4 份真实基金招募书（约 1500 切块）+ 自建 100 题检索评测集为基座：

| 指标 | 基线（纯向量） | 最终（混合检索，agent 自主） | oracle 上限（理想文档过滤） |
|---|---|---|---|
| Hit@1 | 44% | **73%** | 79% |
| Hit@10 | 85% | **94%** | 96% |
| MRR | 0.5614 | **0.8072** | 0.8491 |
| 端到端答案正确率（真实 agent，100 题） | — | **98%** | — |
| 拒答能力（8 题陷阱卷） | — | **8/8** | — |

> oracle 上限 = 评测时直接给定正确文档（--doc-filter），用于测量"文档定位完美时"
> 检索模块的天花板，与 agent 自主成绩分开标注，不混淆口径。

> 泛化与归因（2026-12-01 补）：Holdout 25 题（第 5 份文档，从未参与调参）
> Hit@1 **88%** ≥ 开发集 73%——优化手段泛化到新文档，非过拟合评测集；
> 同 100 题裸模型（不挂任何工具）仅 **49%**——RAG 对正确率的净贡献下限 +49 个百分点，
> "模型背答案"假设不成立。详见 [eval/REPORT.md](eval/REPORT.md)。

关键优化路径：混合检索（BM25+向量 RRF 融合 + BGE reranker）→ 切块参数扫描（400 最优）
→ 页眉噪声过滤 + 章节路径上下文前缀（Contextual Retrieval）→ 文档路由过滤。
每轮实验均有对照数据与假设证伪记录。

- 最终评测结论：[eval/REPORT.md](eval/REPORT.md)
- 完整实验记录：[docs/rag_iteration_roadmap.md](docs/rag_iteration_roadmap.md)
- 评测工具用法：[eval/README.md](eval/README.md)

## 🚀 快速开始

### Docker Compose（推荐）

前置：安装 Docker Desktop；本机已有 HuggingFace 模型缓存与 docling 模型（或首次联网下载）。

```bash
git clone https://github.com/JitaoFu/MyFinancialAssistant.git
cd MyFinancialAssistant
cp .env.example .env   # 填入你的 LLM_API_KEY 等密钥
docker compose up -d --build
# 浏览器打开 http://localhost:8000
```

### 本机开发

```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd demo && python -m chainlit run chainlit_app.py
```

## 📁 项目结构

```
my_financial_assistant/
├── agent/          # ReAct 运行时：推理循环、工具调度、输出风格配置
├── core/
│   ├── llm.py      # LLM 封装（OpenAI 兼容协议）
│   ├── rag/        # RAG 管线：解析/切块/embedding/检索/rerank
│   └── mcp_services/  # MCP client + 三个 server
├── memory/         # Token 预算记忆管理器
demo/               # Chainlit 前端（双主题定制）
eval/               # 评测体系：题库、跑批、裁判、报告
tests/              # 单元测试 + 端到端持久化验证
tools/              # 运维脚本：知识库入库、冒烟测试、模型下载
data/documents/     # 知识库源文档（基金招募书等 PDF）
docs/               # 迭代路线图（实验记录全在这）
```

## 🛠️ 技术栈

Python · DeepSeek（OpenAI 兼容）· FastMCP · Qdrant · rank_bm25 · BGE embedding/reranker ·
docling · Chainlit · Docker Compose

## 🗺️ 后续方向

会话持久化（断线不丢答案）、真·流式输出、embedding 升级 bge-m3。
完整 backlog 见 [docs/rag_iteration_roadmap.md](docs/rag_iteration_roadmap.md) 与
[demo/README.md](demo/README.md)。
