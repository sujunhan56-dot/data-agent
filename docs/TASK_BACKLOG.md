# InsightFlow 任务待办（按优先级）

> 2026-12-18 首次建立，来源：docs/ARCHITECTURE.md 已知问题 + 代码审计。
> 规则：自主开发每轮只做最高优先级一项，开发+测试+更新文档，不推 GitHub 等确认。

## P0 正确性 / 名实不符
- [x] P0-1 会话追问继承丢国家过滤 + Verifier 假检查（2026-12-18 完成）
  - 问题：`_inherit` 只继承年份，docstring/前端却宣称继承国家；上轮「英国2011年…」
    追问「那订单数呢」会悄悄去掉英国过滤，数字口径变化无提示。
  - 问题：Verifier 的 `nonempty_or_explained` 恒为 True，是假检查；
    `readonly_select` 只看 startswith，未真正过 sql_guard。
  - 修复：继承年份/年月/半年/国家（追问已明说国家、或问国家维度、或问海外时不继承）；
    Verifier 四项全部真实判定并附 detail，空结果如实报 result_nonempty=False。
  - 测试：新增 4 个用例（国家+年份继承、显式换国家不被覆盖且空结果如实报告、
    国家维度不继承过滤、年月继承），全套见 PROJECT_STATUS。

## P1 文档一致性（面试可信度）
- [x] P1-1 README 与现状对齐（2026-12-18 19:04 轮完成）：测试数此前审计已对齐 113；
  本轮补接口表全部 13 条路由（/dictionary /quality /rag/search /rag/stats
  /rag/docs 增删 /sessions 删除）、架构图与模块表补 agents/analytics/rag/quality、
  /ask 响应字段与 INSIGHTFLOW_API_KEY 鉴权说明、RAG 未接入 /ask 的局限标注；
  app/main.py 接口 docstring 同步。脚本核对路由无遗漏、无 102/106/48 残留数字，
  pytest 113 passed 复跑确认。

## P1 性能
- [x] P1-2 月度分组慢（2026-12-18 晚完成）：真实库 EXPLAIN+计时对比后
  双管齐下——build_db 加宽表达式索引 idx_valid_month
  `(strftime('%Y-%m',invoice_date), invoice_date, revenue, invoice,
  customer_id, quantity, price) WHERE quantity>0 AND price>0`
  （含 invoice_date 才覆盖、免逐行回表；库约 +64MB），且规则路径时间
  过滤由 strftime 等值改 invoice_date+月份表达式双半开区间谓词
  （旧库未重建走 idx_valid_date、新库走 idx_valid_month，语义等价；
  连续多年合并单区间，不连续只给日期区间 OR）。实测 106 万行中位数：
  单月 397->14ms、2011 逐月 655->120ms、全量月度趋势 987->232ms、
  上半年 467->41ms。新增 tests/test_time_range.py 3 用例（形态/边界
  等价/计划走索引），全套 133 passed，NL2SQL 评测 37/37（旧库实测）。
  注意：现有 retail.db 未动，重跑 scripts/build_db.py 重建才有新索引；
  未重建时日期区间谓词已让带时间过滤的查询走 idx_valid_date。
  残余：无时间过滤的全量分组（国家/商品/复购）仍全扫，属固有成本。

## P2 验证补齐
- [ ] P2-1 Docker 镜像实际 build + 容器内 /health、/ask 冒烟（本机无 Docker 时
  明确标注未验证，不假装通过）。
- [ ] P2-2 LLM 路径真实 key 端到端评测（需用户提供 key；无 key 时保持未测标注）。
- [x] P2-3 RAG 评测扩题（2026-12-18：扩至30题 Recall@3 29/30 MRR0.933 NDCG@3 0.942，拒答5/5，eval/rag_results.json；小语料指标仍不代表大规模效果）

## P3 规模化（暂缓，简历不需要时不做）
- [ ] 前端迁 React+TS；PostgreSQL 方言层；向量 embedding 替换 TF-IDF/BM25。

## 审计新增（2026-12-18）
- [x] P0 group_concat/printf 绕过 + 写接口鉴权 + 输入上限（见 SECURITY_AUDIT.md）
- [x] P1 LLM 非法 SQL 回退规则路径（2026-12-18：返回 SQL 先过 sql_guard
  校验，非法表/函数/写操作/多语句/非法列均回退规则，engine=rule(fallback)、
  intent.fallback_reason 记录原因；预测/归因在调用 LLM 前拒绝；双路径失败
  合并报错。tests/test_llm_fallback.py 9 用例 monkeypatch 模拟 LLM 返回，
  全套 130 passed）。真实 key 端到端评测仍未做，见 P2-2。
- [x] P1 查询并发信号量/限流（2026-12-18：每IP 300次/分钟滑动窗口429 + 重查询并发4/等待5秒503，app/ratelimit.py）
- [x] P1 CI（2026-12-18：.github/workflows/ci.yml，pytest+RAG门禁，本地同命令实测；GitHub Actions 未实际跑，等推送后验证）；Docker build 实测仍未做
- [x] P2 RAG 接入 /ask 引用生成（citations+结论口径依据+knowledge_refused）；留出集 eval_holdout 首跑 NL2SQL 19/20、RAG 7/8 MRR0.812，预测拒绝修复后 NL2SQL 集降级回归

- [x] CSV 数据集上传（2026-12-18：app/datasets.py 类型推断/画像/分组聚合，
  /datasets 接口+前端侧栏上传，限额 5MB/5万行/50列/20数据集，内存存储）
- [x] 报告导出（2026-12-18：app/report.py MD/HTML/CSV，/report/export
  服务端重跑渲染，前端结果卡导出按钮，XSS/公式注入防护）
