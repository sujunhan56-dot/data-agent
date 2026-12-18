# InsightFlow 测试与评测报告（2026-12-18 审计实测）

## 自动化测试

命令：`.venv/bin/python -m pytest tests/ -q`
结果：审计前 **106 passed**（0.85s）；P0 修复后 **113 passed**（1.51s），
1 个 StarletteDeprecationWarning（httpx TestClient 弃用提示）。

构成：72 个 test 函数经参数化展开。按文件：

| 文件 | 函数数 | 覆盖 |
|---|---|---|
| tests/test_analytics.py | 22 | 描述统计/环比/同比/趋势/MAD 异常/相关/排名边界 |
| tests/test_core.py | 14 | SQL 拒绝参数化 17 例、LIMIT、CTE、只读执行、API |
| tests/test_rag.py | 13 | 切分/分词/检索/拒答/增删替换 |
| tests/test_insightflow.py | 10 | /ask 全链路 trace、会话追问、quality、RAG 接口 |
| tests/test_limit_guard.py | 7 | LIMIT 等价写法封顶回归 |
| tests/test_edges.py | 6 | 图表推断/结论模板/边界 |
| tests/test_security_audit.py | 7（新增） | group_concat/printf 拒绝、超长 SQL、巨型单元格、内置文档保护、API Key、输入上限 |

Mock 核查：tests/ 与 scripts/ 无 mock/monkeypatch/patch；
API 测试用 TestClient + 真实小夹具 SQLite 库（13 行），
非真实 106 万行库——大库正确性由 37 题评测覆盖。
无前端自动化测试、无端到端浏览器测试、无 CI（.github 不存在）。

## NL2SQL 评测（真实大库）

命令：`.venv/bin/python scripts/eval.py`（约 57s，exit 0）
结果：**执行成功 35/37，结果正确 37/37**（含 2 题预测/归因按设计拒绝）。
每题手写参考 SQL 独立计算期望，按标量/首行/整表/单元格比对
（容差绝对 0.02 或相对 1e-4），明细 `eval/results.json`。
口径限制：题目覆盖规则路径已支持句式，非留出集；
37/37 只证明已支持句式结果正确，不代表任意问句通过率。
LLM 路径不在评测内（脚本主动 pop LLM_API_KEY），从未端到端验证。

## RAG 评测

命令：`.venv/bin/python scripts/eval_insightflow.py`
结果：**Recall@3 8/8，MRR 0.938**（7 题 rank1、1 题 rank2，
(7+0.5)/8=0.9375）。语料 10 文档/12 chunk/词表 858，
8 题与内置文档同源，无 NDCG、无留出集，小语料指标不代表规模效果。
API 延迟样本本轮 [366,160,718]ms 中位 366ms（3 问句，本机共享 CPU）。

## 未验证项（如实标注）

- Docker 镜像：本机无 Docker，未 build、未容器冒烟。
- LLM 路径：无真实 key，未端到端评测。
- 并发/压测：未做；交叉连接查询靠 10s 熔断，无并发上限。
- 前端：仅此前截图核对，无交互自动化测试。
