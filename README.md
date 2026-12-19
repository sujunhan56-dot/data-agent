# InsightFlow — 企业级智能数据分析与决策支持平台

> 原经营数据 Agent 升级版：多智能体编排（Planner/SQL/Analyst/Verifier/Visualizer/Reporter）+ 确定性分析引擎 + 业务口径 RAG + 数据质量。架构与评测见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。测试 471 passed；NL2SQL 37题正确37/37，扩展回归26/26（scripts/eval_expanded.py，与功能同批写定非留出集），留出集首跑 19/20（修复预测拒绝后 20/20）；RAG 30题 Recall@3 29/30、MRR 0.933（回归8/8、留出7/8、扩题14/14），拒答5/5。新增 CSV 数据集上传画像/聚合、报告导出（MD/HTML/CSV）、月份表达式索引（月度趋势 855→185ms 实测）、无 key 规则扩展（双维度/多指标/阈值/累计移动平均/新增客户等）与本地 Ollama 模型可选路径。

## 原项目说明

自然语言问数 → 生成受限 SQL → 安全校验 → SQLite 只读查询 →
返回表格、图表数据与文字结论。
FastAPI 后端 + 单页前端 (原生 JS/canvas, 无第三方前端依赖)。

## 指标一览

| 指标 | 数值 |
|---|---|
| 数据规模 | 1,067,371 行交易明细 / 53,628 个订单 / 5,942 个客户 / 43 个国家或地区, 2009-12-01 至 2011-12-09 |
| 有效销售口径 | 1,041,670 行参与经营指标, 总销售额 £20,972,594.57 |
| 数据库文件 | `data/retail.db` 约 384 MB, 不入库 (见 `.gitignore`), 由 `scripts/build_db.py` 本地重建 |
| 评测 | 37 题: 执行成功 35/37, 结果正确 37/37 (含 2 题预测/归因按设计拒绝) |
| 测试 | 471 个 pytest 用例全部通过 (2026-12-19 实测), 含恶意/非法 SQL 拒绝、资源绕过、RAG 引用接入、限流、LLM 非法 SQL 回退与无 key 规则扩展回归用例；CI 见 .github/workflows/ci.yml |
| 查询耗时 | 典型问句 `elapsed_ms` 约 0.6–3.8 秒 (2026-12-17 本机共享 CPU 高负载下复测; 国家维度走覆盖索引较快, 按月 `strftime` 分组需扫描有效销售行较慢); 单查询 10 秒超时熔断 |

## 数据

UCI Machine Learning Repository **Online Retail II** (dataset 502, CC BY 4.0):
英国在线零售商真实交易流水, 2009-12-01 至 2011-12-09。

- 唯一派生列 `revenue = quantity * price`, 其余为源数据原值
- 原始文件: `online_retail_ii.zip` (45.6 MB, SHA-256 见建库生成的
  `data/stats.json`)
- 取消单 19,494 行、客户 ID 缺失 243,007 行; 有效销售口径
  (`quantity > 0 AND price > 0 AND invoice NOT LIKE 'C%'`) 过滤后
  1,041,670 行参与经营指标计算
- 原始数据、`data/stats.json` 与 `data/retail.db` 均不入库
  (`.gitignore` 已排除), 克隆后需先建库

## 架构

```mermaid
flowchart LR
    U["浏览器单页前端<br/>static/index.html"] -->|"POST /ask 自然语言"| API["FastAPI<br/>app/main.py"]
    U -->|"POST /query 直查 SQL"| GUARD
    API --> AGENTS["agents 多智能体编排<br/>Planner/SQL/Analyst/Verifier/<br/>Visualizer/Reporter + 会话追问继承"]
    AGENTS --> NL{"nl2sql<br/>app/nl2sql.py"}
    NL -->|"配置 LLM_API_KEY 时"| LLM["LLM 路径<br/>OpenAI 兼容接口"]
    NL -->|"默认 / LLM 失败回退"| RULE["规则意图解析<br/>指标 × 维度 × 过滤 × 形态"]
    LLM --> GUARD["sql_guard 三层校验<br/>词法 / 白名单 / LIMIT 封顶"]
    RULE --> GUARD
    GUARD --> DB[("SQLite retail.db<br/>mode=ro + authorizer<br/>10 秒超时熔断")]
    DB --> ANALYTICS["analytics 确定性分析<br/>描述统计/趋势/异常/排名"]
    ANALYTICS --> OUT["chart 图表规格<br/>conclusion 文字结论<br/>verification 四项真实校验"]
    OUT --> U
    SCHEMA["schema.py 白名单<br/>唯一事实来源"] -.-> NL
    SCHEMA -.-> GUARD
    API -->|"GET /dictionary /quality"| QUALITY["quality 数据字典<br/>与质量报告"]
    API -->|"POST /rag/search 等"| RAG["rag 业务口径检索<br/>TF-IDF + BM25 (+可选向量) + RRF"]
```

| 模块 | 职责 |
|---|---|
| `app/schema.py` | 表/列/函数白名单与有效销售口径, 唯一事实来源 |
| `app/nl2sql.py` | LLM 路径 (OpenAI 兼容接口) + 规则意图解析回退 |
| `app/sql_guard.py` | SQL 安全校验与只读执行 |
| `app/chart.py` | 结果集 → 图表规格推断 (kpi/line/bar/table) |
| `app/conclusion.py` | 结果集 → 文字结论 (单值/排名首位/峰谷/首尾变化) |
| `app/agents.py` | 多智能体编排 (Planner/SQL/Analyst/Verifier/Visualizer/Reporter)、会话追问继承 (年份/年月/半年/国家)、每步 trace |
| `app/analytics.py` | 确定性分析引擎: 描述统计、环比/同比、趋势、异常点、相关性、排名 (纯标准库) |
| `app/rag.py` | 业务口径 RAG: 文档切块、中文 bigram 分词、TF-IDF + BM25 两路打分、RRF 融合, 无关问题拒答; 可选向量路见 `app/embedding.py` |
| `app/embedding.py` | 可选本地语义 embedding (fastembed/ONNX, 默认关闭): 启用后三路 RRF 混合检索, 模型不可用自动回退词法路径 |
| `app/quality.py` | 数据字典与数据质量报告 (缺失/取消单占比等, 只读 SQL) |
| `app/datasets.py` | CSV 数据集: 解析/类型推断/画像/分组聚合 (限额与列名白名单) |
| `app/report.py` | 报告渲染: Markdown/HTML/CSV (转义与公式注入防护) |
| `app/main.py` | FastAPI 接口与前端托管 |
| `static/index.html` | 问数页面, canvas 绘制折线/柱状图 |

### NL2SQL 三条路径

1. **本地模型路径** (可选, 无需 key): 本机装 Ollama 并
   `ollama pull qwen2.5:7b` 后, 设置 `LLM_PROVIDER=ollama`
   (或 `OLLAMA_MODEL=qwen2.5:7b`) 启动, 走本机
   `http://127.0.0.1:11434/v1` 的 OpenAI 兼容接口, 数据不出本机,
   响应 `engine` 标注 `llm(local)`。本机无 Ollama, 此路径仅以
   monkeypatch 模拟 HTTP 回归, 未做真实模型端到端实测。
2. **云端 LLM 路径**: 设置环境变量 `LLM_API_KEY` 后启用
   (`LLM_BASE_URL` / `LLM_MODEL` 可选), 提示词只提供白名单
   schema 与口径, 要求输出单条 SELECT。
   两条模型路径共用回退: 调用失败、或返回 SQL 未通过安全校验时
   自动回退规则路径, 响应 `engine` 标注 `rule(fallback)`、
   `intent.fallback_reason` 记录原因; 预测/归因类问题在调用
   模型前即拒绝。
3. **规则路径** (无 key 无模型时默认, 不调用任何服务): 指标
   (销售额/订单数/客户数/销量/客单价/平均单价/人均消费/每单件数/
   人均订单/商品种类数/国家数/最高最低单价/日均月均/退货金额/
   退货订单数/退货率) × 维度 (日/周/月/季/年/星期/小时/时段/
   工作日周末/上下半年/价格区间/商品编码/国家/商品/客户, 支持
   双维度如「各国家每月销售额」) × 过滤 (年/年月/季度/半年/
   日期区间/最近N月/今年去年/国家中英文名/海外/周末工作日/
   上午下午晚上/客户 ID/商品编码/商品关键词) × 形态 (Top N
   含中文数字/占比/同比/环比/复购/一次性/高频客户/新增客户/
   累计/移动平均/阈值筛选如「销售额超过10万的国家」/多指标同查
   如「各国家销售额和订单数」/两期对比)。人均类指标分子只算
   可识别客户与分母一致; 退货率分母为全部订单; 最近N月相对
   数据集最大日期、今年/去年相对数据集最后年份 2011, intent
   里标注口径。解析不了、或属于预测/归因类问题, 返回 422 并
   说明原因, 不猜测、不静默答错口径。

### SQL 安全校验 (三层)

1. **词法层**: 只允许单条 `SELECT` / `WITH...SELECT`; 禁多语句、注释、
   写关键字 (`INSERT/UPDATE/DELETE/DROP/PRAGMA/ATTACH` 等)。
   禁止词只按标识符判定, 字符串字面量里的同名词 (如过滤值 `'Delete'`)
   不误伤。
2. **白名单层**: 表名只能是 `transactions` 或本查询定义的 CTE;
   每个标识符必须是白名单字段、AS 别名、关键字或白名单函数
   (聚合/`strftime`/`round`/`lag` 等), 未知字段直接拒绝;
   `UNION/EXCEPT/INTERSECT` 禁用; `LIMIT` 按 token 位置自动补齐并封顶 500
   (含 `LIMIT -1` 无上限、`LIMIT offset, count` 逗号式等 SQLite 等价写法,
   表达式/小数 LIMIT 拒绝; 字面量里的 `limit`/注释标记不误伤)。
3. **执行层**: SQLite 以 `mode=ro` 打开; authorizer 只放行
   SELECT/READ/FUNCTION; progress handler 10 秒超时熔断; 结果封顶 500 行。

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 前端页 |
| GET | `/health` | 状态、行数、时间范围、LLM 是否启用 |
| GET | `/schema` | 白名单 schema |
| GET | `/examples` | 示例问题 |
| POST | `/ask` | `{"question": "2011年每月销售额趋势"}`; 可带 `session_id` 追问, 继承上轮年份/年月/半年/国家过滤 |
| POST | `/query` | `{"sql": "SELECT ..."}` 直查, 过同一套校验 |
| GET | `/dictionary` | 数据字典: 表/字段、有效销售口径、币种与数据范围 |
| GET | `/quality` | 数据质量报告: 总行数、客户/商品缺失、非正数量/单价、取消单占比等 |
| POST | `/rag/search` | `{"query": "有效销售口径", "k": 3}` 业务口径检索; 无命中时 `refused: true` |
| GET | `/rag/stats` | 知识库文档/chunk 统计, 含 `embedding` 启用状态/模型/维度/降级原因 |
| POST | `/rag/docs` | 新增/更新口径文档 `{"id", "title", "text"}` (内置文档不可覆盖, 上限 500 篇) |
| DELETE | `/rag/docs/{doc_id}` | 删除口径文档 (内置文档不可删除) |
| DELETE | `/sessions/{session_id}` | 清除会话追问记忆 |
| POST | `/datasets` | 上传 CSV 数据集 `{"name", "csv_text"}` (≤5MB/5万行/50列, 内存存储重启即失, 类型推断+数据画像) |
| GET | `/datasets`、`/datasets/{id}` | 数据集列表 / 详情 (画像+前20行预览) |
| DELETE | `/datasets/{id}` | 删除数据集 |
| POST | `/datasets/{id}/aggregate` | 分组聚合 `{"group_by", "metric", "agg": "sum/avg/count/min/max", "limit"}` (列名白名单防注入) |
| POST | `/report/export` | 报告导出 `{"question", "format": "md/html/csv"}` 服务端重跑问数后渲染下载 (HTML 转义防 XSS, CSV 公式注入防护) |

`/ask` 响应含 `question`、`resolved_question` (继承过滤后的改写问句)、
`session_id`、`inherited` (本轮继承项)、`sql`、`engine`
(rule/llm/rule(fallback))、`intent`、`columns`、`rows`、`row_count`、
`elapsed_ms`、`chart` 规格 (`kpi`/`line`/`bar`/`table`)、`conclusion`
文字结论、`analysis` (确定性分析结果)、`verification` (四项真实校验:
sql_guard 复检/行数上限/有限值/结果非空)、`trace` (各 agent 耗时与状态)
与 `sources`。

鉴权 (可选): 设置环境变量 `INSIGHTFLOW_API_KEY` 后, `/query`、
`/rag/docs` 的写/删、`/datasets` 上传/删除与 `/sessions/{session_id}` 删除必须带
`X-API-Key` 头; 未设置时为本地演示开放模式, 部署到公网前必须设置
或置于反向代理鉴权之后。

## 快速开始

```bash
# 1. 建虚拟环境并装依赖
# 只运行服务装 requirements.txt；跑测试装 requirements-dev.txt（含 pytest）
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt

# 2. 建库: 下载原始 zip (45.6 MB) 并生成 data/retail.db (约 384 MB)
#    已有 data/retail.db 可跳过; 该文件不入库, 克隆后必须执行这一步
.venv/bin/python scripts/build_db.py

# 3. 启动服务, 打开 http://localhost:8000
.venv/bin/uvicorn app.main:app --port 8000

# 4. 跑测试 (471 个)
.venv/bin/python -m pytest tests/ -q

# 5. 跑 37 题评测, 明细写 eval/results.json
.venv/bin/python scripts/eval.py
```

可选向量检索: `pip install -r requirements-embedding.txt` 后设置
`INSIGHTFLOW_EMBEDDING_MODEL=default` 启用本地 embedding 混合检索
(bge-small-zh-v1.5 ONNX, 首次下载约 91MB 到 ~/.cache/insightflow-models,
之后可离线, 无 key); 不设置则纯 TF-IDF/BM25, 模型不可用自动回退,
状态见 `GET /rag/stats` 的 `embedding` 字段。对照评测:
`.venv/bin/python scripts/eval_rag_embedding.py`。

可选模型路径: 本地 Ollama 设置 `LLM_PROVIDER=ollama` (无需 key,
见上「NL2SQL 三条路径」), 或云端设置 `LLM_API_KEY` (及可选的
`LLM_BASE_URL`、`LLM_MODEL`); 都不设置则全程走规则路径, 不发请求。
`/health` 的 `llm` 字段报告当前模型 provider/model/是否本地。

Docker: `docker build -t data-agent . && docker run -p 8000:8000 -v $PWD/data:/app/data:ro data-agent`
(本机无 Docker, 镜像 build 未实测; 2026-12-18 以镜像 COPY 清单隔离 staging +
全新 venv 只装生产依赖实跑冒烟: 无数据挂载 /health 503, 挂载后 /health、/、/ask 均 200。
数据目录需挂载或先建库; 生产依赖不含 pytest, 见 requirements-dev.txt。)

## 运行示例

以下为 2026-12-17 本机以 uvicorn 启动后实际调用 `/ask` 的响应摘录
(规则路径, 未配置 LLM; 省略了 `chart.labels`/`chart.values` 与
`elapsed_ms`, 其余字段与数值均为真实返回, 未做改动):

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"2011年每月销售额趋势"}'
```

```json
{
  "question": "2011年每月销售额趋势",
  "engine": "rule",
  "intent": {"metric": "销售额", "dimension": "月份", "limit": 100},
  "sql": "SELECT strftime('%Y-%m', invoice_date) AS month, ROUND(SUM(revenue),2) AS revenue FROM transactions WHERE quantity > 0 AND price > 0 AND invoice NOT LIKE 'C%' AND strftime('%Y', invoice_date) = '2011' GROUP BY month ORDER BY month ASC LIMIT 100",
  "columns": ["month", "revenue"],
  "rows": [
    ["2011-01", 691364.56], ["2011-02", 523631.89],
    ["2011-03", 717639.36], ["2011-04", 537808.62],
    ["2011-05", 770536.02], ["2011-06", 761739.9],
    ["2011-07", 719221.19], ["2011-08", 759138.38],
    ["2011-09", 1058590.17], ["2011-10", 1154979.3],
    ["2011-11", 1509496.33], ["2011-12", 638810.68]
  ],
  "row_count": 12,
  "chart": {"type": "line", "x": "month", "y": "revenue"},
  "conclusion": "共 12 个月, 销售额峰值在 2011-11(£1,509,496.33), 谷值在 2011-02(£523,631.89); 从 2011-01 到 2011-12 下降 7.6%。"
}
```

注: 2011-12 只有 12-01 至 12-09 的数据, 当月数值不可与整月直接比,
结论里的首尾变化也受此影响。

## 验证结果 (实测)

- 测试 471/471 通过 (2026-12-19 实测, 见 docs/TEST_REPORT.md), 含恶意/非法 SQL 拒绝用例 (删改/多语句/系统表/
  `readfile`/注释注入/CTE 内嵌 DELETE/UNION/未知字段等), 以及 LIMIT
  500/501 边界、字面量内禁止词、图表推断回退、结论模板分支等边界用例
  (`tests/test_edges.py`), 以及 LIMIT 等价写法封顶回归 (`tests/test_limit_guard.py`)。
- 评测集 37 题 (`scripts/eval.py`): 每题带手写参考 SQL 独立计算期望值,
  按标量/首行/整表/单元格逐项比对。执行成功 35/37, 结果正确 37/37;
  未执行的 2 题是预测/归因类问题, 按设计明确拒绝并计入正确。
  评测题覆盖的是规则路径已支持的句式, 不是留出集, 分数只说明
  已支持句式的结果正确性, 不代表任意自然语言问句的通过率。
- 留出集 (`scripts/eval_holdout.py`, 与 37 题不重叠的新句式 20 题 +
  RAG 新问法 8 题, 2026-12-18 写定首跑): NL2SQL 正确 19/20
  (失败: 「明年销售额会涨吗」返回历史数冒充预测, 已通用修复未来
  时间词拒绝, 修复后复跑 20/20, 本集自此降级为回归集);
  RAG Recall@3 7/8、MRR 0.812 (未针对失败题调检索)。
- `/ask` 已接入 RAG: 响应附 `citations` (口径文档 chunk 原文+引用
  标识), 结论标注口径依据, 无命中 `knowledge_refused=true` 不编造;
  `/rag/docs` 新增文档对 `/ask` 立即生效 (同一知识库实例)。
- 限流: `/ask` `/query` `/rag/search` 每 IP 默认 300 次/分钟
  (env `INSIGHTFLOW_RATE_LIMIT_PER_MINUTE`, 0=禁用) 超限 429;
  重查询并发默认 4 (env `INSIGHTFLOW_MAX_CONCURRENT_QUERIES`)
  等待 5 秒仍满返回 503。进程内计数, 多实例需网关层全局限流。
- 示例: 「2011年每月销售额趋势」返回 12 个月数据 (2011-11 最高
  £1,509,496.33), 图表类型推断为 line (见上「运行示例」);
  「销售额最高的5个国家」首位 United Kingdom。
- 查询耗时见「指标一览」; 国家/商品/客户维度有部分覆盖索引,
  按月分组走 `strftime` 表达式, 需扫描有效销售行, 相对较慢。

## 局限

- 规则路径覆盖单/多指标、单/双维度及占比/同比/环比/复购/累计/
  移动平均/阈值筛选等固定形态 (扩展回归 26/26, 与功能同批写定
  非留出集); 三维分组、多指标同比/占比、嵌套复合条件
  (如「订单数超过 100 的国家里客单价最高」)、多表关联、自由
  表述的同义句式不在覆盖内, 会被拒绝或需走模型路径。双维度
  组合与日序列可能超过 500 行上限截断, intent.note 标注。
- 商品维度按商品名称 (description) 分组, 同名不同编码会合并;
  `Manual`、`DOTCOM POSTAGE` 等非商品行也在源数据内, 排名时会出现。
- 2011-12 只有 12-01 至 12-09 的数据, 当月数值不可与整月直接比。
- 模型路径 (本地 Ollama/云端) 已实现提示词与 SQL 抽取/校验/
  非法 SQL 回退链路 (monkeypatch 模拟 HTTP 的回归测试覆盖),
  本机无 Ollama 且无可用 key, 未做真实模型端到端实测; 其输出
  与规则路径过同一套安全校验。
- RAG 已接入 `/ask` 引用生成 (见上); 默认 TF-IDF/BM25 小语料
  (内置 10 文档), 评测规模小, 不代表大规模语料效果。可选向量路
  (app/embedding.py, 默认关闭): 本地 ONNX 模型 bge-small-zh-v1.5
  (512 维, 缓存约 91MB, 无 key、数据不出本机) 做三路 RRF 混合
  检索, 模型/依赖不可用自动回退词法路径。同一 30 题集实测
  (scripts/eval_rag_embedding.py, 2026-12-19): 混合与词法同为
  Recall@3 29/30、MRR 0.933、拒答 5/5, 排名无变化——小语料上
  向量路没有带来指标提升, 不宣称提升; 8 题集外口语改写探针
  词法命中 3/8、混合 6/8, 价值在词面零重叠时的语义召回。
  向量拒答阈值 0.48 在该 35 题上校准 (相关题最高余弦最低
  0.555、拒答题最高 0.405), 换语料需重新校准。
- 数据为 2009–2011 年零售流水, 金额 GBP; 客户 ID 缺失行不计入
  客户维度统计。
- 默认单机 SQLite, 适合分析型只读问数; 并发写入与行级权限不在范围内。
- PostgreSQL 方言层 (app/dialect.py, 2026-12-19): 设置
  INSIGHTFLOW_DATABASE_URL 后 /ask /query /quality /health 走 PG
  (先跑 scripts/build_postgres.py 建表灌数; docker-compose 有可选
  postgres profile), 未设置仍走 SQLite。规则 SQL 经等价翻译
  (strftime/date/julianday/ROUND 双参/LIKE 大小写/LIMIT 逗号式/
  ORDER BY NULL 序含窗口内) + PG 守卫复检 + 只读事务 +
  statement_timeout 执行。真实 PG 16.2 已实测: 106 万行同题双库
  对照与 1007 题句式扫掠 (868 执行成功/137 拒绝/2 报错已修复)、
  API 端到端通过。已知残余差异: ROUND 半分边界/AVG 末位
  (numeric vs double)、并列行顺序、无 NULLIF 除零 PG 报错、
  date() 月末加月钳制、LLM 生成 SQL 在 HAVING/WHERE 用输出
  别名时 PG 报错 (规则路径已重复表达式)。目标生产库仍需按
  环境复验连接/权限/索引。
