# eval/ — RAG 检索评测专区

评测相关的一切都在这个目录，不用去别处找。

```
eval/
├── README.md                ← 你在这里
├── questions/               题库：4 份招募书 × 25 题 = 100 题
│   ├── eval_*.json          每题带 doc_id / 题型 / 难度 / evidence 答案锚点
│   ├── refusal/             拒答陷阱卷（8 题，独立评测，不混入主线）
│   └── raw/                 题库原始手稿（未入库的附件文本）
├── corpus/                  语料缓存：4 份招募书 PDF 解析+清洗后的纯文本
├── reports/                 评测报告（gitignore 不入库，可再生；结论见 REPORT.md）
├── run_rag_eval.py          ▶ 检索评测执行器（Hit@K/MRR）
├── run_answer_eval.py       ▶ 答案正确率评测（生成层，走真实 agent+LLM 裁判）
├── eval_failure_analysis.py 未命中题逐题归因
├── inspect_chunks.py        切块质量体检
├── parse_cache.py           PDF → corpus/ 缓存（PDF 变动后重跑）
└── build_eval_set.py        题库构建/校验
```

## 常用命令（项目根目录运行）

```bash
# 跑评测（hybrid=生产口径，GPU 全程约 40s；报告自动存入 reports/）
.financial_assistant/Scripts/python.exe eval/run_rag_eval.py --mode hybrid --tag myrun

# 未命中题归因（默认取 reports/ 里最新报告）
.financial_assistant/Scripts/python.exe eval/eval_failure_analysis.py --chunk-size 400

# 答案正确率评测（生成层，真实 agent + LLM 裁判，断点续跑）
.financial_assistant/Scripts/python.exe eval/run_answer_eval.py --tag myrun

# 拒答能力评测（8 题陷阱卷，--glob 指向 refusal/ 子目录）
.financial_assistant/Scripts/python.exe eval/run_answer_eval.py --glob "refusal/*.json" --tag refusal-v1

# 切块体检
.financial_assistant/Scripts/python.exe eval/inspect_chunks.py "eval/corpus/A股ETF建信招募书.txt" --chunk-size 400

# PDF 变了重新生成语料缓存
.financial_assistant/Scripts/python.exe eval/parse_cache.py "data/documents/A股ETF建信招募书.PDF"
```

## 关键结论在哪看

**[REPORT.md](REPORT.md)** —— 最终评测成绩、方法、未命中分析，一眼看结果就看它。
迭代过程（实验对比、假设证伪记录）和后续计划在
[../docs/rag_iteration_roadmap.md](../docs/rag_iteration_roadmap.md)。
reports/ 里的 json 是原始运行记录，可随时用上面的命令重新生成，不入库。
