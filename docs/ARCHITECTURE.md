# InsightFlow 架构说明

## 定位
自然语言业务问题 -> 受限 SQL -> 只读查询 -> 确定性统计分析 -> 图表/结论/溯源。
模型可选 (本地 Ollama 无需 key / 云端 key) 且只做 NL2SQL；所有数字由 SQL 与 Python 计算，可复现。

## 模块
| 模块 | 职责 |
|---|---|
| app/agents.py | Planner/SQL/Analyst/Verifier/Visualizer/Reporter 编排、trace、会话继承 |
| app/nl2sql.py | 本地Ollama/云端LLM(OpenAI兼容,可选) + 规则意图解析回退 (多指标/双维度/阈值/累计等)，解析不了明确拒绝 |
| app/dialect.py | 连接配置/标识符/占位符 + SQLite→PostgreSQL 等价翻译 (真实 PG 16.2 已实测) |
| app/sql_guard.py | 词法/白名单/LIMIT封顶 + SQLite mode=ro + authorizer + 10s熔断 |
| app/analytics.py | 描述统计/环比/同比/趋势回归/MAD异常/Pearson/排名份额 |
| app/rag.py | 业务口径知识库：chunk + TF-IDF/BM25 (+可选向量路) RRF + 引用 + 无关拒答 |
| app/embedding.py | 可选本地 embedding (fastembed/ONNX bge-small-zh-v1.5, 默认关闭, 失败回退词法) |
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
- pytest 471 passed（2026-12-19 向量 embedding 混合检索后）
- RAG 混合检索对照 (scripts/eval_rag_embedding.py): 30题词法与混合同为 Recall@3 29/30、MRR 0.933、拒答5/5, 排名无变化; 8题集外口语探针词法3/8、混合6/8
- NL2SQL 扩展回归 26/26（scripts/eval_expanded.py，与功能同批写定非留出集）
- RAG 30题：Recall@3 29/30、MRR 0.933、NDCG@3 0.942，拒答 5/5，scripts/eval_rag.py
- 月份索引 idx_valid_month：月度趋势全量 855→185ms、2011逐月 652→117ms
  （106万行实测中位数，scripts/add_month_index.py 幂等迁移+计时）

## 已知问题/技术债
- 前端为原生JS单页而非React+TS（无构建、部署简单，功能完整；规模化再迁移）
- SQLite 单表为默认；PostgreSQL 可选 (INSIGHTFLOW_DATABASE_URL
  切换入口, scripts/build_postgres.py 建表灌数, 真实 PG 16.2
  双库对照+1007 题扫掠已实测, 残余差异见 README 局限)
- 规则NL2SQL覆盖经营句式（含多指标/双维度/阈值/累计/新增客户），长尾问题靠模型路径（本地Ollama可选、非法SQL已回退规则），真实模型端到端未测（本机无Ollama无key）
- RAG默认本地TF-IDF/BM25; 可选向量路 (INSIGHTFLOW_EMBEDDING_MODEL, 本地ONNX约91MB, 默认关闭、失败回退) 小语料30题无指标提升, 价值在语义召回; 小语料指标不代表大规模效果
- Docker镜像未实际build验证（本机无Docker）；2026-12-18 已做静态审查修复（生产依赖拆出pytest、.dockerignore排除resume/私下文件、健康检查超时）并以镜像COPY清单隔离staging+全新venv实跑/health、/ask冒烟通过，真实build仍待有Docker环境验证
