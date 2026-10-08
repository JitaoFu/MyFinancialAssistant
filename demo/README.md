# Web Demo（Chainlit 版）

金融助手的聊天界面 demo。主程序 `chainlit_app.py`，主题样式在 `public/`。

## 运行

```bash
# 项目根目录，PATH 含 venv 的 Scripts（MCP 子进程要用 venv 的 python）
cd demo && python -m chainlit run chainlit_app.py
# 浏览器打开 http://localhost:8000
```

注意：必须在 `demo/` 目录下启动，`.chainlit/config.toml` 和 `public/` 才会生效；
改 `config.toml` 后要重启服务才生效（CSS 文件本身改了就生效，刷新即可）。

## 主题

两版主题结构完全对齐，只差配色：

| 主题 | 文件 | 风格 |
|---|---|---|
| 黑蓝极客（默认） | `public/theme-blue.css` | 近黑底 + 蓝色渐变辉光，亮蓝 #38BDF8 交互色 |
| 紫气东来 | `public/custom.css` | 深紫罗兰底 + 薰衣草紫 #A78BFA 交互色 |

**页面上切换**：右下角有「⇄」换肤按钮（`public/theme-switcher.js`，由 config 的
`custom_js` 注入），点击即切，选择存浏览器 localStorage，刷新/重开都记得。
config 里的 `custom_css` 只是首次访问的默认值。改样式时两版改同样的选择器、只换色值。

## 下一步迭代方向（排期未定，按优先级）

1. **表格细节优化** —— 招募书答案常带表格（费率结构、申赎规则）。现已去网格线，
   但长表格的横向滚动、列宽分配、窄屏溢出还没处理。
2. **工具调用结果显示优化** —— 折叠头文案已改顺（"已使用 检索与推理 · N 次工具调用"）；
   下一步是展开内容的排版：工具入参/返回的长文本截断、检索结果里的来源文档名
   和相关度展示得更直观。
3. **页面瑕疵处理** —— 零散视觉问题随用随收：Chainlit 默认组件残留样式、
   窄窗口/小屏适配未验证、欢迎页文案等。
4. **终止本轮对话按钮** —— agent 长跑时用户无法中断，需要一个停止按钮：
   前端打断 + 后端取消当前 run（asyncio cancel），按钮状态随运行/空闲切换。
5. **真·流式输出** —— 现在是 run 跑完后把答案切块伪流式吐出，首字延迟高。
   需要 LLM 流式生成 → agent 逐 token 透传 → `msg.stream_token` 实时上屏。
6. **工具调用后偶发"一直转圈"不返回**（2026-09-23 记录，**当晚已确诊根因**）——
   复现路径：让 agent 拉 200 日 K 线做技术分析（工具执行时间长，打断窗口大）。
   根因链条：① run 执行工具期间被打断（刷新/关闭页面 → asyncio CancelledError，
   `gather(return_exceptions=True)` 拦不住 BaseException），assistant 的 tool_calls
   消息已入历史但 tool 结果永远没补上；② 对话历史留下"孤儿 tool_calls"，
   而配对校验 `_ensure_tool_pairing` 只在超预算裁剪时才跑，预算内不触发；
   ③ 下一条消息把污染历史发给 DeepSeek → 400「tool_calls must be followed by
   tool messages」；④ run 收到 error 事件直接 return，前端从未收到任何消息，
   转圈无人收尾；⑤ 同一会话每条新消息都踩同一颗雷，只能开新会话。
   修复方案（三层）：A. agent 层兜底：run 无论以何种方式退出（含 CancelledError），
   给未完成的 tool_call 补"已中断"tool 消息；B. 防御层：配对校验改为每次调 LLM 前
   无条件执行；C. 前端层：模型调用失败要作为正式消息渲染，结束转圈。
   ✅ 当晚已修复 + 回归测试（tests/agent/test_orphan_tool_calls.py）。
7. **长跑完成后前端未渲染（2026-09-23 晚确诊）** —— 症状：后端完整答完
   （日志有全文），用户页面仍无限转圈。推测：数分钟长跑期间 websocket 断连，
   run 结束后 stream_token 发往死连接，加载动画无人收尾。与第 6 条是"姊妹篇"：
   6 是中断毒死历史（已修），7 是断连丢答案。根治方案是接入 Chainlit 数据层
   （会话持久化）：历史入库后刷新不丢答案、断线重连能找回——顺带解决
   "刷新即清空聊天记录"的体验短板。轻量缓解：前端检测断线并提示"请刷新"。
8. **行情接口修复，覆盖更多数据** —— 目前很多行情接口返回不稳定，有些接口甚至是用不了的
