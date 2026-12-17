# 经营数据 Agent

自然语言问数 → 生成受限 SQL → 安全校验 → SQLite 只读查询 →
返回表格、图表数据与文字结论。
FastAPI 后端 + 单页前端 (原生 JS/canvas, 无第三方前端依赖)。

## 数据

UCI Machine Learning Repository **Online Retail II** (dataset 502, CC BY 4.0):
英国在线零售商真实交易流水, 2009-12-01 至 2011-12-09。

- 1,067,371 行交易明细, 53,628 个订单, 5,942 个客户, 43 个国家/地区
- 有效销售口径 (`quantity > 0 AND price > 0 AND invoice NOT LIKE 'C%'`)
  总销售额 £20,972,594.57
- 唯一派生列 `revenue = quantity * price`, 其余为源数据原值
- 原始文件: `online_retail_ii.zip` (45.6 MB, SHA-256 见 `data/stats.json`),
- 取消单 19,494 行、客户 ID 缺失 243,007 行, 按有效销售口径过滤后
  1,041,670 行参与经营指标计算
- 构建: `python scripts/build_db.py` (下载原始 zip 并建库, 含覆盖索引;
  原始数据与数据库不入库, 见 `.gitignore`)

## 架构

```
问题 ──► nl2sql ──► sql_guard ──► SQLite (mode=ro) ──► chart + conclusion ──► 前端
         LLM/规则     三层校验        只读+超时熔断        图表规格/文字结论
```

| 模块 | 职责 |
|---|---|
| `app/schema.py` | 表/列/函数白名单与有效销售口径, 唯一事实来源 |
| `app/nl2sql.py` | LLM 路径 (OpenAI 兼容接口) + 规则意图解析回退 |
| `app/sql_guard.py` | SQL 安全校验与只读执行 |
| `app/chart.py` | 结果集 → 图表规格推断 (kpi/line/bar/table) |
| `app/conclusion.py` | 结果集 → 文字结论 (单值/排名首位/峰谷/首尾变化) |
| `app/main.py` | FastAPI 接口与前端托管 |
| `static/index.html` | 问数页面, canvas 绘制折线/柱状图 |

### NL2SQL 两条路径

1. **LLM 路径**: 设置 `LLM_API_KEY` 后启用 (`LLM_BASE_URL` / `LLM_MODEL`
   可选), 提示词只提供白名单 schema 与口径, 要求输出单条 SELECT;
   调用失败自动回退规则路径并在响应 `engine` 字段标注。
2. **规则路径** (无 key 时默认, 不调用任何外部服务): 指标 (销售额/
   订单数/客户数/销量/客单价/平均单价/退货金额/退货订单数) × 维度
   (月/季/年/星期/国家/商品/客户) × 过滤 (年/年月/半年/国家/海外/
   客户 ID/商品关键词) × 形态 (Top N/占比/同比/环比/复购率/两期对比)。
   解析不了、或属于预测/归因类问题, 返回 422 并说明原因, 不猜测。

### SQL 安全校验 (三层)

1. **词法层**: 只允许单条 `SELECT` / `WITH...SELECT`; 禁多语句、注释、
   写关键字 (`INSERT/UPDATE/DELETE/DROP/PRAGMA/ATTACH` 等)。
2. **白名单层**: 表名只能是 `transactions` 或本查询定义的 CTE;
   每个标识符必须是白名单字段、AS 别名、关键字或白名单函数
   (聚合/`strftime`/`round`/`lag` 等), 未知字段直接拒绝;
   `UNION/EXCEPT/INTERSECT` 禁用; `LIMIT` 自动补齐并封顶 500。
3. **执行层**: SQLite 以 `mode=ro` 打开; authorizer 只放行
   SELECT/READ/FUNCTION; progress handler 10 秒超时熔断; 结果封顶 500 行。

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 前端页 |
| GET | `/health` | 状态、行数、时间范围、LLM 是否启用 |
| GET | `/schema` | 白名单 schema |
| GET | `/examples` | 示例问题 |
| POST | `/ask` | `{"question": "2011年每月销售额趋势"}` |
| POST | `/query` | `{"sql": "SELECT ..."}` 直查, 过同一套校验 |

`/ask` 响应含 `sql`、`engine` (rule/llm/rule(fallback))、`intent`、
`columns`、`rows`、`elapsed_ms`、`chart` 规格 (`kpi`/`line`/`bar`/`table`)
与 `conclusion` 文字结论。

## 运行

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/build_db.py        # 首次建库 (已有 data/retail.db 可跳过)
.venv/bin/uvicorn app.main:app --port 8000  # 打开 http://localhost:8000
.venv/bin/python -m pytest tests/ -q        # 30 个测试
.venv/bin/python scripts/eval.py            # 37 题评测, 明细写 eval/results.json
```

可选 LLM: `LLM_API_KEY=... LLM_BASE_URL=https://api.openai.com/v1 LLM_MODEL=gpt-4o-mini`

Docker: `docker build -t data-agent . && docker run -p 8000:8000 -v $PWD/data:/app/data data-agent`
(本机无 Docker, 构建未实测; 数据目录需挂载或先建库。)

## 验证结果 (实测)

- 测试 30/30 通过, 含 16 类恶意 SQL 拒绝用例 (删改/多语句/系统表/
  `readfile`/注释注入/CTE 内嵌 DELETE/UNION/未知字段等)。
- 评测集 37 题 (`scripts/eval.py`): 每题带手写参考 SQL 独立计算期望值,
  按标量/首行/整表/单元格逐项比对。执行成功 35/37, 结果正确 37/37;
  未执行的 2 题是预测/归因类问题, 按设计明确拒绝并计入正确。
  评测题覆盖的是规则路径已支持的句式, 不是留出集, 分数只说明
  已支持句式的结果正确性, 不代表任意自然语言问句的通过率。
- 示例: 「2011年每月销售额趋势」返回 12 个月数据 (2011-11 最高
  £1,509,496.33), 图表类型推断为 line; 「销售额最高的5个国家」
  首位 United Kingdom。
- 全表聚合走覆盖索引, 单查询约 0.2–0.9 秒 (本机实测)。

## 局限

- 规则路径覆盖单指标单维度及占比/同比/环比/复购等固定形态;
  复合条件 (如「订单数超过 100 的国家里客单价最高」)、多表关联、
  自由表述的同义句式不在覆盖内, 会被拒绝或需走 LLM 路径。
- 商品维度按商品名称 (description) 分组, 同名不同编码会合并;
  `Manual`、`DOTCOM POSTAGE` 等非商品行也在源数据内, 排名时会出现。
- 2011-12 只有 12-01 至 12-09 的数据, 当月数值不可与整月直接比。
- LLM 路径已实现提示词与 SQL 抽取/校验链路, 无可用 key 时未做
  端到端实测; 其输出与规则路径过同一套安全校验。
- 数据为 2009–2011 年零售流水, 金额 GBP; 客户 ID 缺失行不计入
  客户维度统计。
- 单机 SQLite, 适合分析型只读问数; 并发写入与行级权限不在范围内。
