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

### chunk_size 参数扫描（2026-09-21，GPU，overlap=120 固定）

| chunk_size | 模式 | 块数 | Hit@1 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|---|---|---|
| 400 | vector | 1506 | 39.0% | 67.0% | 79.0% | 0.5122 |
| **400** | **hybrid** | 1506 | **67.0%** | **90.0%** | 94.0% | **0.7689** |
| 500 | vector | 1211 | 41.0% | 77.0% | 84.0% | 0.5443 |
| 500 | hybrid | 1211 | 60.0% | 87.0% | 93.0% | 0.7281 |
| **600** | **vector** | 1021 | **44.0%** | **77.0%** | 85.0% | **0.5614** |
| 600 | hybrid | 1021 | 62.0% | 87.0% | **94.0%** | 0.7317 |
| 800 | vector | 797 | 40.0% | 69.0% | 87.0% | 0.5387 |
| 800 | hybrid | 797 | 55.0% | 82.0% | 87.0% | 0.6653 |
| 1000 | vector | 678 | 40.0% | 71.0% | 84.0% | 0.5267 |
| 1000 | hybrid | 678 | 53.0% | 79.0% | 88.0% | 0.6430 |

结论：**生产走 hybrid，最优切块是 400 而不是 600**——Hit@1 67%（+5）、Hit@5 90%（+3）、
MRR 0.7689（+0.037），且 cs600 的两个遗留问题在 cs400 自行消失（etf-003 hybrid 回退、
hsi-001 噪声标题题均转为命中）。vector 单路则是 600 最优（44/77/0.5614），符合直觉：
小块语义不完整、纯向量吃亏，但 BM25+reranker 恰好补上了这个短板。
块数代价：1021→1506（+47%），入库与检索耗时在 GPU 下可忽略。
大块（800/1000）全面最差，可能因 bge-small-zh-v1.5 最大输入 512 token 被截断。
报告：`eval_results/eval_20260921_0126*~0133*_{vector,hybrid}_cs{400,500,600,800,1000}.json`。

### 上下文前缀 + 噪声过滤（2026-09-21，cs400，1488 块）

 splitter 两项改造叠加后的**当前最佳**（对比对象为同尺寸 cs400、无改造版）：

| 指标 | vector 前 → 后 | hybrid 前 → 后 |
|---|---|---|
| Hit@1 | 39.0% → **46.0%** | 67.0% → **73.0%** |
| Hit@5 | 67.0% → **79.0%** | 90.0% → 89.0% |
| Hit@10 | 79.0% → 83.0% | 94.0% → 94.0% |
| MRR | 0.5122 → **0.5986** | 0.7689 → **0.8072** |
| 命中且属正确文档 | 67/79 → 77/83 | 79/94 → **88/94** |

改动内容：① 页眉/页码/折行残片噪声过滤（`## 网址：…`、`## 12`、`## （ 57`）；
② 标题层级栈 + 每块头部拼【文档名 > 祖先章节】前缀（Contextual Retrieval）；
③ `Chunk` 扩为 content/doc_id/chunk_id/metadata，pipeline 入库链路随之修复。
收益：hsi-025、hsi-009 转命中；dcyx-025 金块名次 459→82（仍出榜，但大幅逼近）。
代价：gold-001（名次 15 擦边）、gold-003（55）新掉队；gold-021 被错误父标题
"基金管理人的承诺"进一步带偏（81→255）——源文档结构问题，留待后续。
报告：`eval_results/eval_20260921_1153*~12*_prefix_*.json`，
归因：`eval_results/failure_analysis_prefix_hybrid.txt`。

## 迭代 Backlog（按预期收益排序）

### P0 — 剩余 6 道未命中题归因（cs400 hybrid，2026-09-21 已逐题解剖）

逐题诊断报告：`eval_results/failure_analysis_cs400_hybrid.txt`。6 题归为四类病因：

| 题号 | 金块名次(前→后) | 病因 | 修复方向 |
|---|---|---|---|
| ~~hsi-025~~ ✅ | 43 → 命中 | 页眉噪声标题污染 | 噪声过滤 + 前缀，已救回 |
| gold-021 | 81 → 255 | 源文档错钉标题"基金经理承诺"，前缀把错误父标题放大 | 源文档结构问题；或检索侧 doc 过滤 |
| gold-004 | 38 → 26 | 跨库撞车（四份文档"组合限制"条款模板雷同） | doc 命名空间 / 元数据过滤 |
| dcyx-025 | 459 → 82 | 机构名录块语义稀释（电话传真地址淹没"律师事务所"） | 前缀已大幅逼近；余量靠 query 扩展/embedding 升级 |
| gold-016 | 26 → 84 | 答案是英文 ETF 名（abrdn/SPDR…），中文问句 embed 不上 | embedding 升级（bge-m3）或表格标题富化 |
| ~~hsi-009~~ ✅ | 14 → 命中 | 召回擦边 | 前缀已救回 |
| gold-001 ⚠️新掉队 | — → 15 | 召回擦边 | reranker max_length 512 实验时观察 |
| gold-003 ⚠️新掉队 | — → 55 | 跨库撞车 | 同 gold-004 |

- [x] **噪声标题过滤 + 上下文前缀**（splitter，2026-09-21）：见上方"当前最佳"表，
      hybrid Hit@1 67→73、MRR 0.7689→0.8072、正确文档率 79/94→88/94
- [ ] **跨库撞车**：检索侧 doc 命名空间/元数据过滤，或把"命中且属正确文档"纳入主指标
      （当前 88/94）——预计救 gold-003、gold-004
- [ ] gold-016 留待 embedding 升级实验；gold-001 留待 reranker max_length 512 实验；
      dcyx-025（82 名）留待 query 扩展/HyDE 实验
- [ ] gold-021：源文档标题层级错乱（"份额转换"条款挂在"基金经理承诺"下），
      splitter 侧难修，优先用检索侧方案覆盖

### P1 — 混合检索调优
- [ ] **etf-003 回退现象**：cs600 下纯向量能命中、hybrid 反而丢——RRF 融合中 BM25 稀释了
      向量优势。实验：调 RRF 的 k 值 / 两路加权（注：cs400 下此题转为命中）
- [x] **chunk_size 扫描**：400~1000 五档对比完成——hybrid 最优 400、vector 最优 600，
      见上方扫描表
- [ ] **embedding 升级实验**：bge-small-zh → bge-base-zh / bge-large-zh / bge-m3，
      量化维度提升收益（gold-016 英文实体题是关键观察样本）

### P2 — 工程债
- [x] **pipeline ↔ splitter 接口断裂**：`split()` 现收 `text=/doc_id=/metadata=`，
      `Chunk` 携带 doc_id/chunk_id/metadata，pipeline 调用链已对齐
      （端到端入库验证已完成，见下）
- [x] `Chunk` 增加 chunk_id/doc_id/metadata 字段；评测脚本 BM25 适配器已消除，
      `bm25_store.add_documents` 的 type() 兼容壳保留防外部调用
- [x] `section_path` 字段已删除（vector_store/rag_server 共 3 处）——
      章节身份由文本前缀承载，metadata 保持精简
- [x] **pipeline 端到端验证**（2026-09-21，Qdrant docker）：分段冒烟
      （`tools/smoke_ingest.py`）+ 完整 `process()` 各跑通一次，入库→双路检索→删除全绿。
      顺带揪出并修复三个 pipeline 存量 bug：
      ① `DocumentParser()` 未传本地模型路径，无代理环境初始化时联网卡死
      （已改传 `config.docling_model_path`）；② HF 离线模式只在评测工具里设置，
      pipeline 路径会卡在 HF HEAD 重试（已在 config.py 集中 `setdefault`）；
      ③ `join_broken_paragraphs`/`collapse_cjk_spaces` 漏导入（NameError）
- [ ] reranker `max_length` 回 512：GPU 已就位（torch 2.13.0+cu130，hybrid 全程约 40s），
      撤掉 256 妥协后重跑一轮验证指标是否变化
- [ ] **pipeline 解析无缓存**：`process()` 每次全量跑 docling（大 PDF 数分钟），
      同文档重复入库应跳过解析（parse_cache 机制目前只服务评测）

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

# 检索评测（GPU 下 vector ≈20s / hybrid ≈40s 全程；支持断点续跑——被杀后直接重跑同一条命令）
# 设备无需手动指定：config.py 自动检测 CUDA，强制 CPU 用 EMBEDDING_DEVICE=cpu 前缀
.financial_assistant/Scripts/python.exe tools/run_rag_eval.py --mode vector --tag xxx
.financial_assistant/Scripts/python.exe tools/run_rag_eval.py --mode hybrid --tag xxx

# 失败归因
.financial_assistant/Scripts/python.exe tools/eval_failure_analysis.py
```
