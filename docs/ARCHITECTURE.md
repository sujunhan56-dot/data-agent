# InsightFlow 架构说明

## 定位
自然语言业务问题 -> 受限 SQL -> 只读查询 -> 确定性统计分析 -> 图表/结论/溯源。
LLM 可选且只做 NL2SQL；所有数字由 SQL 与 Python 计算，可复现。

## 模块
| 模块 | 职责 |
|---|---|
| app/agents.py | Planner/SQL/Analyst/Verifier/Visualizer/Reporter 编排、trace、会话继承 |
| app/nl2sql.py | LLM(OpenAI兼容,可选) + 规则意图解析回退，解析不了明确拒绝 |
| app/sql_guard.py | 词法/白名单/LIMIT封顶 + SQLite mode=ro + authorizer + 10s熔断 |
| app/analytics.py | 描述统计/环比/同比/趋势回归/MAD异常/Pearson/排名份额 |
| app/rag.py | 业务口径知识库：chunk + TF-IDF/BM25 + RRF + 引用 + 无关拒答 |
| app/quality.py | 数据字典与数据质量报告 |
| app/datasets.py | CSV 上传: 类型推断/画像/分组聚合，内存存储限额防滥用 |
| app/report.py | 报告导出 MD/HTML/CSV，转义防 XSS/公式注入 |
| app/chart.py / conclusion.py | 图表规格推断、模板结论（只陈述可读事实） |
| static/index.html | 单页前端：对话/历史/SQL/表格/canvas图表/结论/trace/RAG |

## API
GET /health /schema /examples /dictionary /quality /rag/stats
POST /ask {question,session_id?} /query {sql} /rag/search {query,k} /rag/docs
DELETE /rag/docs/{id} /sessions/{id} /datasets/{id}
POST /datasets /datasets/{id}/aggregate /report/export；GET /datasets /datasets/{id}

## 安全边界
单条 SELECT/WITH、禁注释多语句写关键字、表/函数白名单、LIMIT封顶500、
只读连接+authorizer、超时熔断、预测/归因问题拒绝不臆测。

## 评测（真实运行）
- NL2SQL 37题：执行35/37，正确37/37（含2题按设计拒绝），scripts/eval.py
  注：高负载下曾有6题10s超时；月份表达式索引落地后月度查询走覆盖索引。
- RAG 8题：Recall@3 8/8，MRR 0.938，scripts/eval_insightflow.py
- API延迟样本：429/191/667ms，中位429ms（本机共享CPU，样本小）
- pytest 234 passed（2026-12-18 CSV数据集/报告导出/RAG扩题/月份索引后）
- RAG 30题：Recall@3 29/30、MRR 0.933、NDCG@3 0.942，拒答 5/5，scripts/eval_rag.py
- 月份索引 idx_valid_month：月度趋势全量 855→185ms、2011逐月 652→117ms
  （106万行实测中位数，scripts/add_month_index.py 幂等迁移+计时）

## 已知问题/技术债
- 前端为原生JS单页而非React+TS（无构建、部署简单，功能完整；规模化再迁移）
- SQLite 单表；PostgreSQL 需替换 sql_guard 方言层
- 规则NL2SQL覆盖经营句式，长尾问题靠LLM路径（非法SQL已回退规则）且未做真实key端到端评测
- RAG为本地TF-IDF/BM25非向量embedding，小语料指标不代表大规模效果
- Docker镜像未在本机实际build验证（无docker环境时以Dockerfile静态审查为准）
