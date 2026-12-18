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
- [ ] P1-1 README 与现状对齐：顶部 102 passed 与正文「48 个测试」矛盾；
  接口表补 /dictionary /quality /rag/* /sessions；架构图补 agents/analytics/rag；
  「验证结果」「快速开始」中的测试数同步。改完逐项核对数字来源，不写未实测值。

## P1 性能
- [ ] P1-2 月度分组慢：评估给 build_db 加表达式索引
  `(strftime('%Y-%m',invoice_date), revenue, invoice, customer_id) WHERE quantity>0 AND price>0`
  或生成列 month + 索引；用 EXPLAIN QUERY PLAN + 真实库计时对比后再定，
  注意 retail.db 不入库、需说明重建才生效。目标：月度趋势查询不再全扫有效销售行。

## P2 验证补齐
- [ ] P2-1 Docker 镜像实际 build + 容器内 /health、/ask 冒烟（本机无 Docker 时
  明确标注未验证，不假装通过）。
- [ ] P2-2 LLM 路径真实 key 端到端评测（需用户提供 key；无 key 时保持未测标注）。
- [ ] P2-3 RAG 评测扩题（现 8 题小语料，指标不代表大规模效果）。

## P3 规模化（暂缓，简历不需要时不做）
- [ ] 前端迁 React+TS；PostgreSQL 方言层；向量 embedding 替换 TF-IDF/BM25。

## 审计新增（2026-12-18）
- [x] P0 group_concat/printf 绕过 + 写接口鉴权 + 输入上限（见 SECURITY_AUDIT.md）
- [ ] P1 LLM 非法 SQL 回退规则路径 + 真实 key 端到端评测
- [ ] P1 查询并发信号量/限流（交叉连接占满线程池）
- [ ] P1 CI（pytest+eval 门禁）；Docker build 实测
- [ ] P2 RAG 接入 /ask 引用生成；评测扩题与留出集
