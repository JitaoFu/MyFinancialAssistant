# RAG 模块优化路线图

> 维护方式：每完成一项就把实测数字填进对应小节，保持「假设 → 实验 → 数据 → 结论」闭环。
> 评测入口：`tools/run_rag_eval.py`，题库：`eval_questions/`，语料：`data/parsed_cache/`，
> 历史报告：`eval_results/`。

## 当前里程碑（2026-09-20）

- ✅ 表格感知切分器：表格原子化组块，大表按行续接 + 表头自动重复，docling 装饰字符压缩
- ✅ 切块体检工具：`tools/inspect_chunks.py`（含表格拦腰截断检测）
- ✅ 评测集：4 份招募书 × 25 题 = 100 题，带 `doc_id` + 逐字验证的 `evidence` 锚点
- ✅ 评测执行器：纯向量 / 混合检索双模式，断点续跑，Hit@K / MRR / 分维度拆解

### 实测基线（chunk_size=600, bge-small-zh, 1021 块 × 100 题）

| 指标 | 纯向量 | 混合检索(BM25+RRF+Reranker) |
|---|---|---|
| Hit@1 | 44.0% | **62.0%** |
| Hit@5 | 77.0% | **87.0%** |
| Hit@10 | 85.0% | **94.0%** |
| MRR | 0.5614 | **0.7317** |
| 未命中 | 15 题 | 6 题 |

关键结论：① 失败主因是检索排序而非切块（金块全部完整存在）；② BM25 让 negative 题
翻倍（33%→67%）；③ reranker 救回了大部分"金块排 11~20 名"的擦边题。

## 迭代 Backlog（按预期收益排序）

### P0 — 剩余 6 道未命中题归因与优化
- [ ] **噪声标题过滤**：hsi-001 金块钉的标题是 `## 网址：www.amcfortune.com`，
      语义被污染。splitter 钉回标题时过滤网址/页眉类伪标题
- [ ] **跨库撞车**：dcyx-025（律所条款四份文档模板雷同）。方向：检索侧 doc 命名空间、
      元数据过滤，或把"命中且属正确文档"纳入主指标（当前 hybrid 为 77/94）
- [ ] **gold-021 / gold-004 / gold-016**：金块未进候选池（top20），需要逐题再归因

### P1 — 混合检索调优
- [ ] **etf-003 回退现象**：纯向量能命中、hybrid 反而丢——RRF 融合中 BM25 稀释了
      向量优势。实验：调 RRF 的 k 值 / 两路加权
- [ ] **chunk_size 扫描**：600 vs 800 vs 1000 对比（`--chunk-size` 一条命令一组）
- [ ] **embedding 升级实验**：bge-small-zh → bge-base-zh / bge-large-zh，量化维度提升收益

### P2 — 工程债
- [ ] **pipeline ↔ splitter 接口断裂**：`document_process_pipeline.py` 期望
      `split(text=, metadata=)` 且用 `c.chunk_id/c.metadata`，当前 `Chunk` 只有
      `content/meta`——真实入库链路目前会崩，接 MCP 前必须修
- [ ] `Chunk` 增加 `chunk_id/doc_id/metadata` 字段，消除 BM25 适配器
- [ ] reranker CPU 提速：`max_length=256` 已加（30s→16s/题），生产 GPU 部署后回 512

### P3 — 主线推进
- [ ] 生成侧评测：当前只评检索命中率，接 LLM 后加"答案正确率"评测（LLM-as-judge）
- [ ] 修复 pipeline 后四份招募书正式入库回归
- [ ] RAG 接入 MCP server → 接入 agent（主线终点）

## 复现命令

```bash
# 语料缓存（PDF 变动后 --force 重跑）
.financial_assistant/Scripts/python.exe tools/parse_cache.py "A股ETF建信招募书.PDF"

# 切块体检
.financial_assistant/Scripts/python.exe tools/inspect_chunks.py "data/parsed_cache/A股ETF建信招募书.txt"

# 检索评测（hybrid 在 CPU 上约 25 分钟，支持断点续跑——被杀后直接重跑同一条命令）
.financial_assistant/Scripts/python.exe tools/run_rag_eval.py --mode vector --tag xxx
.financial_assistant/Scripts/python.exe tools/run_rag_eval.py --mode hybrid --tag xxx

# 失败归因
.financial_assistant/Scripts/python.exe tools/eval_failure_analysis.py
```
