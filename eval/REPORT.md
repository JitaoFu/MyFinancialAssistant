# RAG 检索模块评测报告

> 本报告是 RAG 检索模块的**最终结论文档**：评测对象、方法、最终成绩、未命中分析、复现方式。
> 迭代过程与后续计划见 [RAG 模块优化路线图](../docs/rag_iteration_roadmap.md)；工具用法见 [eval/README.md](README.md)。

## 结论（TL;DR）

在 4 份基金招募书 × 100 道带答案锚点的题目上，混合检索的最终成绩：

| 指标 | 最初基线（纯向量） | **最终（混合检索）** | 提升 |
|---|---|---|---|
| Hit@1（第 1 名即命中） | 44% | **73%** | +29 |
| Hit@5 | 77% | **89%** | +12 |
| Hit@10 | 85% | **94%** | +9 |
| MRR（排名质量，越接近 1 越好） | 0.5614 | **0.8072** | +0.2458 |
| 命中且属正确文档 | — | **88/94** | — |

三项关键优化，均经对照实验验证（实验数据见路线图）：

1. **混合检索**：BM25 关键词 + bge 向量 → RRF 融合 → bge-reranker-v2-m3 精排（Hit@1 +18）
2. **chunk_size 400 + 页眉噪声过滤**（Hit@1 +5）
3. **上下文前缀**：每个块拼上【文档名 > 章节路径】（Hit@1 +6，命中且属正确文档 79→88）

**下一步**：RAG 接入 MCP server → 接入 agent（主线终点）。

## 评测对象

- **语料**：4 份公募基金招募说明书，PDF 经 docling 解析后缓存在 `eval/corpus/`
- **题库**：100 题（每份招募书 25 题），每题带逐字答案锚点（evidence），位于 `eval/questions/`
- **切块配置**：chunk_size=400、overlap=120，共 1488 块

## 评测方法

- **判命中**：检索出的块文本逐字包含该题的 evidence 锚点即算命中，全自动判定，无人工成分
- **指标**：
  - **Hit@K** — 检索结果前 K 名里有没有藏着答案的那个块
  - **MRR** — 答案块的排名质量分（排第 1 得 1 分、第 2 得 1/2、第 3 得 1/3……取平均）
  - **命中且属正确文档** — 命中的块同时来自该题对应的那份招募书（防止跨库撞车刷分）
- **两种模式对照**：
  - `vector`：纯向量检索（bge-small-zh-v1.5）
  - `hybrid`：BM25 + 向量 → RRF 融合 → bge-reranker-v2-m3 精排（生产口径，本报告成绩均指此模式）

## 未命中分析（剩余 6 题）

| 题号 | 金块名次 | 病因 |
|---|---|---|
| gold-021 | 255 | 源文档标题层级错乱，"份额转换"条款被挂在"基金经理承诺"标题下 |
| gold-003 | 55 | 跨库撞车：四份招募书的"组合限制"条款模板雷同，互相抢排名 |
| gold-004 | 26 | 同上（跨库撞车） |
| gold-016 | 84 | 答案是英文 ETF 名（abrdn/SPDR），中文问题与英文答案语义对不上 |
| dcyx-025 | 82 | 答案在机构名录块，80% 是电话地址，"律师事务所"关键词被稀释 |
| gold-001 | 15 | 擦边：金块排第 15，差几名进前 10 |

对应的修复方向（按优先级）见路线图的 Backlog P0。

## 复现

```bash
# 语料缓存（PDF 变动后 --force 重跑）
.financial_assistant/Scripts/python.exe eval/parse_cache.py "A股ETF建信招募书.PDF"

# 切块体检
.financial_assistant/Scripts/python.exe eval/inspect_chunks.py "eval/corpus/A股ETF建信招募书.txt" --chunk-size 400

# 检索评测（GPU 下 vector ≈20s / hybrid ≈40s；断点续跑——被杀后直接重跑同一条命令）
# 设备无需手动指定：config.py 自动检测 CUDA，强制 CPU 用 EMBEDDING_DEVICE=cpu 前缀
.financial_assistant/Scripts/python.exe eval/run_rag_eval.py --mode vector --tag xxx
.financial_assistant/Scripts/python.exe eval/run_rag_eval.py --mode hybrid --tag xxx

# 失败归因（默认取 eval/reports/ 里最新报告）
.financial_assistant/Scripts/python.exe eval/eval_failure_analysis.py --chunk-size 400
```

原始评测报告（每次运行的完整 JSON/Markdown）在 `eval/reports/`，可再生，不入库。
