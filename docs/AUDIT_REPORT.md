# InsightFlow 全面审计报告（2026-12-18）

审计对象：`~/workspace/projects/data-agent` 本地工作区（对应 GitHub
sujunhan56-dot/data-agent，本地无 .git 目录，未推 GitHub）。
方法：逐文件读源码 + 实际运行测试/评测/攻击探针，不以 README 为据。

## 结论先行

项目是真实可运行的系统，不是空壳：规则 NL2SQL、SQL 安全校验、确定性
统计、TF-IDF/BM25+RRF 检索、单页前端均有真实实现且指标可复现。
但"企业级"名实有差距：无默认鉴权、无 CI、Docker 未实测、LLM 路径
未端到端验证、RAG 未接入问答生成、Agent 是确定性流水线而非自主规划。
审计发现 3 类 P0 已当场修复（见 SECURITY_AUDIT.md），测试由 106 增至 113。

## 指标独立复现（2026-12-18 实测）

| 自述指标 | 复现结果 | 口径说明 |
|---|---|---|
| 106 测试 | ✅ 审计前 `pytest tests/ -q` = 106 passed, 0.85s, 1 warning | 72 个 test 函数经参数化展开为 106；多为小夹具库单元/API 测试，非真实大库 |
| NL2SQL 37/37 | ✅ `scripts/eval.py` 执行成功 35/37、结果正确 37/37，exit 0 | 含 2 题预测/归因按设计拒绝计入正确；题目为规则路径已支持句式，非留出集，不代表任意问句通过率 |
| RAG MRR 0.938 | ✅ `scripts/eval_insightflow.py` Recall@3 8/8、MRR 0.938 | 8 题中 7 题 rank1、1 题 rank2，(7+0.5)/8=0.9375；语料仅 10 文档/12 chunk，题目与内置文档同源，小语料指标 |
| API 延迟中位 429ms | 本轮复测样本 [366,160,718]ms，中位 366ms | 仅 3 个问句样本，本机共享 CPU，不构成性能结论 |

审计修复后测试为 **113 passed**（新增 7 个安全回归用例）。

## 模块真实性核查

| 模块 | 真实实现 | 证据 | 缺陷/名实差距 |
|---|---|---|---|
| NL2SQL 规则路径 | ✅ 指标×维度×过滤×形态意图解析，解析不了 422 拒绝 | `app/nl2sql.py:rule_nl2sql` | 单指标单维度；同义长尾句式会被拒；无 JOIN 生成、无自动纠错重试 |
| NL2SQL LLM 路径 | ⚠️ 代码完整（提示词/抽取/回退）但从未用真实 key 端到端验证 | `app/nl2sql.py:llm_nl2sql` | LLM 返回非法 SQL 时直接 422，不回退规则、不纠错；无重试；intent 为空 dict |
| SQL 安全 | ✅ 词法+白名单+LIMIT 封顶+mode=ro+authorizer+10s 熔断，多层真实 | `app/sql_guard.py:validate_sql/run_query` | 审计前 group_concat/printf 可绕过行数封顶（已修）；非 AST 解析，靠分词+白名单，当前探针未发现写绕过 |
| Agent 编排 | ⚠️ Planner/SQL/Analyst/Verifier/Visualizer/Reporter 流水线+trace+会话继承真实 | `app/agents.py:InsightFlow.ask` | 无自主规划/工具选择/并行/重试；Planner 只是追问继承改写；Verifier 只做结果形状检查，不校验数值正确性 |
| 统计分析 | ✅ 描述统计/环比/同比/趋势回归/MAD 异常/Pearson/排名，纯 Python 确定性计算 | `app/analytics.py:analyze_result` | 只分析已返回的 ≤500 行结果集；同比按结果内月份标签匹配 |
| RAG | ⚠️ 切分/bigram 分词/TF-IDF+BM25+RRF/引用/拒答真实 | `app/rag.py:KnowledgeBase.search` | 无 embedding/向量库/rerank 模型；**未接入 /ask 生成**，只是独立检索接口+前端检索框；内存存储，重启丢失用户文档 |
| 前端 | ✅ 1405 行原生 JS 单页，对话/历史/SQL/表格/canvas 图表/trace/RAG 检索，esc() 转义普遍 | `static/index.html` | 非 React+TS；无前端自动化测试；历史存 localStorage |
| 数据层 | ✅ UCI Online Retail II 真实数据 1,067,371 行，派生列仅 revenue | `scripts/build_db.py`，`data/retail.db` 384MB 不入库 | SQLite 单表；月度 strftime 分组全扫较慢（评测 37 题约 57s） |
| 部署/工程 | ⚠️ Dockerfile/compose/.env.example 存在，非 root 用户+健康检查 | `Dockerfile` | 本机无 Docker，**镜像从未实际 build**；无 CI；依赖已锁定版本但含 pytest 在生产 requirements；无日志系统/请求追踪 |

## Mock 与硬编码核查

- tests/ 与 scripts/ 中无 mock/monkeypatch/patch 使用（grep 核实），
  测试用真实小夹具 SQLite 库与 TestClient 真实调用链。
- 无硬编码查询结果；结论由 `app/conclusion.py` 模板从结果集生成，
  只陈述可读事实，不归因不预测。
- 示例问题、内置 RAG 文档为静态内容，属产品配置非冒充功能。
- `面试准备-私下看.md`、`resume/` 存在于工作区，推送时必须排除
  （此前推送已排除并远程核验）。

## 问题分级

- P0（已修）：group_concat/printf 资源与导出绕过；写接口无鉴权且
  内置口径文档可被覆盖/删除；输入无长度上限（详见 SECURITY_AUDIT.md）。
- P1：LLM 路径未验证且非法 SQL 不回退；RAG 未接入问答；无 CI；
  Docker 未实测；无并发/速率限制，交叉连接类查询可占用 10s 熔断窗口；
  README 接口表缺 /dictionary /quality /rag/* /sessions（测试数已对齐）。
- P2：月度分组性能；前端无测试；会话无用户隔离（session_id 48bit
  随机，删除接口已纳入可选鉴权）；RAG 评测仅 8 题；NL2SQL 无留出集。
- P3：React 迁移、PostgreSQL 方言、embedding 检索——简历阶段不做。

## 简历可用性判断

- 可写：106→113 测试、NL2SQL 37 题结果正确（含口径注）、RAG
  Recall@3 8/8 MRR 0.938（须注 8 题小语料）、SQL 多层安全校验、
  确定性统计引擎。面试须能解释：为什么拒绝 UNION、LIMIT 等价写法
  封顶、authorizer 作用、RRF 公式、同比口径、2011-12 不完整月。
- 不可写：企业级生产系统、自主多 Agent 规划、向量 RAG、LLM 路径
  效果、Docker 已验证部署、高并发性能。
