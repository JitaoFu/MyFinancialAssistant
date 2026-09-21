# eval/ — RAG 检索评测专区

评测相关的一切都在这个目录，不用去别处找。

```
eval/
├── README.md                ← 你在这里
├── questions/               题库：4 份招募书 × 25 题 = 100 题
│   ├── eval_*.json          每题带 doc_id / 题型 / 难度 / evidence 答案锚点
│   └── raw/                 题库原始手稿（未入库的附件文本）
├── corpus/                  语料缓存：4 份招募书 PDF 解析+清洗后的纯文本
├── reports/                 评测报告（gitignore 不入库，可再生；结论见 docs/roadmap）
├── run_rag_eval.py          ▶ 评测执行器（主入口）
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

# 切块体检
.financial_assistant/Scripts/python.exe eval/inspect_chunks.py "eval/corpus/A股ETF建信招募书.txt" --chunk-size 400

# PDF 变了重新生成语料缓存
.financial_assistant/Scripts/python.exe eval/parse_cache.py "A股ETF建信招募书.PDF"
```

## 关键结论在哪看

`docs/rag_iteration_roadmap.md` —— 当前最佳成绩、各实验对比、未命中题归因、
下一步计划，全部以它为准。reports/ 里的 json 是原始运行记录，可随时用上面的
命令重新生成，不入库。
