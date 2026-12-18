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
- 月度分组慢已修（见文末本轮 P1-2）；无时间过滤的全量分组仍全扫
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

## 本轮开发（2026-12-18 19:04）
完成 TASK_BACKLOG P1-1 README 对齐收尾：接口表补齐全部 13 条路由
（/dictionary /quality /rag/* /sessions 删除）、架构图与模块表补
agents/analytics/rag/quality、/ask 响应字段（resolved_question/inherited/
analysis/verification/trace/sources）与 INSIGHTFLOW_API_KEY 可选鉴权说明、
局限补 RAG 未接入 /ask；app/main.py docstring 同步。脚本核对 README
覆盖全部路由、无旧测试数残留；pytest 113 passed 复跑确认。未推 GitHub。
下一优先级：P1-2 月度分组性能（表达式索引/生成列，需 EXPLAIN+计时对比）。

## 本轮完善（2026-12-18 晚，RAG/CI/限流/留出评测）
- RAG 接入 /ask：knowledge 步检索口径，响应 citations（chunk 原文+引用标识），
  结论标注口径依据，无命中 knowledge_refused=true；main 注入同一知识库实例，
  /rag/docs 新增文档对 /ask 立即生效；前端来源卡片展示引用片段。
- 限流：app/ratelimit.py 滑动窗口每 IP 300 次/分钟（env 可调/禁用）超限 429
  带 Retry-After，/health 豁免；重查询并发信号量默认 4、等待 5 秒满返 503。
- CI：.github/workflows/ci.yml（compileall+pytest+RAG 门禁 eval_rag.py）；
  NL2SQL 评测需 384MB 数据库不入库，CI 不跑。本地同命令实测通过，
  GitHub Actions 本身未实际运行（未推送）。
- 留出评测 scripts/eval_holdout.py（新句式 20 题+RAG 新问法 8 题）首跑：
  NL2SQL 19/20（「明年会涨吗」冒充预测，已通用修复未来词拒绝，复跑 20/20，
  本集降级回归）；RAG Recall@3 7/8、MRR 0.812（未调检索凑分）。
- 全套 121 passed（113+8 新增）。未推 GitHub，等确认。
  已知：复购类查询在真实库偶发超 10 秒熔断（P1-2 月度/分组扫描问题，未在本轮处理）。

## 本轮完善（2026-12-18 晚，LLM 非法 SQL 回退）
- P1-2 月度索引已有 bench_copy.db 实测痕迹（idx_valid_month），疑似另一轮
  在做，为避免撞车本轮改做审计 P1「LLM 非法 SQL 回退」。
- app/nl2sql.py：LLM 返回 SQL 先过 sql_guard.validate_sql，非法
  （表/函数/列不在白名单、写操作、多语句）或调用失败均回退规则路径，
  engine=rule(fallback)，intent.fallback_reason 记录原因；规则也解析
  不了时合并报错不猜测。预测/归因类在调用 LLM 前即拒绝，防历史数冒充预测。
- tests/test_llm_fallback.py 新增 9 用例（monkeypatch 模拟 LLM 返回，
  非真实 key）；全套 130 passed，eval_rag 门禁复跑 8/8、MRR 0.938 不变。
- README/ARCHITECTURE 测试数对齐 130，LLM 回退与未做真实 key 实测标注更新。
- 未推 GitHub。残余：P1-2 月度分组性能、P2-1 Docker build、P2-2 LLM
  真实 key 端到端（需用户 key）、P2-3 RAG 扩题。

## 本轮开发（2026-12-18 晚，P1-2 月度分组性能）
真实库副本 EXPLAIN+计时（每查询 5 次取中位数）对比三方案后定版：
build_db 加宽表达式索引 idx_valid_month（月份表达式+invoice_date+指标列，
部分索引，库约 +64MB），规则路径时间过滤改双半开区间谓词（日期区间+
月份表达式区间，规划器自选索引；旧库未重建也能走 idx_valid_date，
同比改 include_time=False 不再靠字符串前缀剥离）。结果：单月
397->14ms、2011 逐月 655->120ms、全量月度趋势（销售额+订单数）
987->232ms、上半年 467->41ms、2011 全年 420->167ms；双谓词与旧
strftime 写法在真实库及边界合成库上结果逐行等价。新增
tests/test_time_range.py 3 用例，全套 133 passed；NL2SQL 评测在未重建
的旧 retail.db 上复跑 37/37（54s，多耗在参考 SQL 旧写法与无过滤分组）。
README/ARCHITECTURE 测试数对齐 133。现有 retail.db 未改动，重跑
scripts/build_db.py 才有新索引。未推 GitHub。
下一优先级：P2-1 Docker build 实测（无 Docker 则标注未验证）。

## 本轮完善（2026-12-18 晚，月份索引/CSV/报告/RAG扩题）
- 月份索引：build_db DDL 已含 idx_valid_month；新增 scripts/add_month_index.py
  幂等迁移已有库并 EXPLAIN+计时。真实库 106 万行实测（中位数）：
  月度趋势全量 855→185ms、2011 逐月 652→117ms，均走覆盖索引；
  复购 620ms 走客户索引（宽索引规划器不选、INDEXED BY 被白名单拒，
  未硬凑）。库文件 384→470MB。tests/test_month_index.py 覆盖幂等与走索引。
- CSV 数据集：app/datasets.py（解析/中文表头/类型推断/画像 mean/median/std/
  top_values/分组聚合列名白名单），接口 POST/GET/DELETE /datasets、
  POST /datasets/{id}/aggregate，前端侧栏上传+画像+聚合。限额
  5MB/5万行/50列/20数据集，内存存储重启即失，上传/删除需 API Key（若设置）。
- 报告导出：app/report.py 渲染 MD/HTML/CSV（HTML 转义防 XSS、CSV 公式
  注入防护），POST /report/export 服务端重跑问数渲染下载，前端结果卡
  导出 MD/HTML 按钮。
- RAG 扩题：30 题（回归8+留出8+扩题14）Recall@3 29/30、MRR 0.933、
  NDCG@3 0.942，拒答 5/5；唯一失败为既有留出题如实保留。
  scripts/eval_rag.py 门禁含扩题组，明细 eval/rag_results.json。
- 全套 234 passed。未推 GitHub，等确认。
  残余：P2-1 Docker build、P2-2 LLM 真实 key 端到端（需用户 key）。

- 2026-12-18 前端去 AI 味改版：深蓝 SaaS 风（圆角卡片/胶囊标签/亮蓝）改为纸面报表风——暖纸底、墨字、发丝线分隔、衬线标题与结论、方角、账本绿仅用于链接/状态/图表；功能与接口不变，截图 `screenshots/insightflow-home-v2.png`、`insightflow-result-v2.png`。未推 GitHub。
