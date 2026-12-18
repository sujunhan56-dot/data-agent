# InsightFlow 项目状态

> 本文件与 TASK_BACKLOG.md 于 2026-12-18 首次建立（此前只有 ARCHITECTURE.md，
> 自主开发任务引用的两份文件实际不存在）。每次自主开发后更新本文件与 backlog。

## 定位
原经营数据 Agent（data-agent）升级版：多智能体编排（Planner/SQL/Analyst/
Verifier/Visualizer/Reporter）+ 确定性分析引擎 + 业务口径 RAG + 数据质量。
代码在 `~/workspace/projects/data-agent/`，未推送 GitHub（等用户确认）。

## 当前状态（2026-12-18 晚实测）
- pytest 106 passed（2026-12-18 本轮后实测；开发前基线 102，1 个 StarletteDeprecationWarning）
- NL2SQL 37 题正确 37/37（含 2 题预测/归因按设计拒绝）；RAG Recall@3 8/8、MRR 0.938
- 数据：UCI Online Retail II，1,067,371 行，`data/retail.db` 本地重建、不入库
- API：/health /schema /examples /dictionary /quality /rag/* /ask /query /sessions
- LLM 路径可选（OpenAI 兼容），无 key 时规则路径，不发外部请求

## 已知问题（详见 TASK_BACKLOG.md）
- README 顶部与正文指标不一致（102 vs 48 个测试、接口表缺新端点）
- 月度分组走 strftime 扫描，有效销售行全扫，慢（曾致评测 6 题 10s 超时）
- Docker 镜像未实际 build 验证；LLM 路径未做真实 key 端到端评测
- 前端原生 JS 单页（1405 行），非 React+TS；SQLite 单表

## 本轮开发（2026-12-18 18:40）
完成 TASK_BACKLOG P0-1：会话追问继承国家/年月/半年（原只继承年份，会悄悄
改口径），Verifier 假检查改为四项真实判定（sql_guard 复检、行数上限、
有限值、结果非空含聚合 NULL 判定），会话 dict 加锁。新增 4 个回归测试，
106 passed；RAG 评测复跑 Recall@3 8/8、MRR 0.938 不变。未推 GitHub。
下一优先级：P1-1 README 文档对齐。

## 全面审计（2026-12-18 晚）
独立复现：106 passed、NL2SQL 执行35/37正确37/37、RAG Recall@3 8/8 MRR 0.938。
P0 已修：group_concat/printf 资源绕过（移出函数白名单+SQL长度/单元格/结果体积上限
+SQLite setlimit）、写接口可选 INSIGHTFLOW_API_KEY 鉴权+内置RAG文档防覆盖删除、
输入长度上限。新增 tests/test_security_audit.py 7 用例，全套 113 passed。
报告：docs/AUDIT_REPORT.md、docs/SECURITY_AUDIT.md、docs/TEST_REPORT.md。
README/ARCHITECTURE 测试数对齐 113。未推 GitHub。
残余 P1：LLM路径未端到端验证、RAG未接入/ask、无CI、Docker未build、无并发限流。
