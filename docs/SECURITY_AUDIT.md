# InsightFlow 安全审计（2026-12-18）

范围：SQL 注入/只读绕过、资源耗尽、API 鉴权、RAG 文档完整性、
输入限制、密钥管理、前端 XSS。方法：读源码 + 本地只读探针实测。
所有 P0 已修复并有回归测试（`tests/test_security_audit.py`，7 用例）。

## P0 已修复

### 1. group_concat / printf 绕过行数封顶（资源耗尽 + 批量导出）
- 探针（修复前均 validate 通过且可执行）：
  `SELECT group_concat(description) FROM transactions` 可把整表拼成
  单个巨型单元格；`SELECT printf('%10000000c','x') ... LIMIT 1`
  可任意分配内存（实测 length=1,000,000 正常返回）。
- 根因：`app/schema.py` 函数白名单含 group_concat、printf；
  MAX_ROWS=500 只封行数不封单行体积。
- 修复：白名单移除两函数；`app/sql_guard.py` 新增 SQL 长度上限
  10,000 字符、单单元格上限 10,000 字符、结果总体积上限 2MB；
  执行层加 SQLite `setlimit(SQLITE_LIMIT_LENGTH, 1_000_000)` 纵深防御。

### 2. 写接口无鉴权 + 内置口径文档可篡改
- 修复前：`POST /rag/docs` 可覆盖内置口径文档（如 valid-sales）、
  `DELETE /rag/docs/{id}` 可删除，`DELETE /sessions/{id}`、
  `POST /query` 均无任何鉴权。公网部署即知识库完整性失守。
- 修复：新增可选 `INSIGHTFLOW_API_KEY` 环境变量，设置后写接口与
  /query 必须带 `X-API-Key` 头（401）；内置文档 id 覆盖/删除一律
  403（与鉴权无关）；知识库文档数上限 500。
- 残余：未设置 key 时仍为开放本地演示模式——公网部署必须设置 key
  或置于反向代理鉴权后，README/部署时须明示。/ask 未纳入鉴权
  （前端直连场景），LLM 成本滥用靠部署层限流，列 P1。

### 3. 输入无长度上限（DoS 面）
- 修复前：question/sql/doc text 无上限，超大文档触发 RAG 全量重建
  索引（O(语料) 每次增删），内存无界。
- 修复：Pydantic Field 上限——question/query 500、sql 10,000、
  doc id 100/title 200/text 50,000、session_id 64、rag k 1..10。

## 已防住（探针实测拒绝）

- 写操作/多语句/注释注入/PRAGMA/ATTACH/readfile：词法层拒绝。
- 系统表与未知表/字段：`sqlite_master`、子查询内系统表、未知列均
  被表/字段白名单拒绝；`UNION` 禁用，递归 CTE 因需 UNION 被拒。
- LIMIT 等价写法（-1、逗号式、表达式）封顶或拒绝，有专项测试
  `tests/test_limit_guard.py`。
- 执行层 mode=ro + authorizer（仅 SELECT/READ/FUNCTION/RECURSIVE）
  + 10s progress 熔断，即使校验被绕过也不能写库。

## 残余风险（未修，P1/P2）

- 无并发/速率限制：自连接交叉查询
  （`transactions a JOIN transactions b ON 1=1`）可通过校验，
  靠 10s 熔断兜底，同步端点线程池可被少量请求占满。公网部署需
  反向代理限流或查询并发信号量。
- OFFSET 分页可逐批导出全表（500 行/次）：数据集为公开 UCI 数据，
  当前可接受；换私有数据时必须鉴权+审计日志。
- Prompt Injection：LLM 路径问题直拼提示词，但输出 SQL 仍过
  sql_guard，注入上限是生成一条白名单内只读查询；RAG 文档不进入
  LLM 生成（未接入），恶意文档指令当前无执行面，前端 esc() 转义
  防存储型 XSS（renderSourceCard/表格/SQL 高亮均转义，抽查通过）。
- 密钥：.env.example 中 LLM_API_KEY 为空，compose 用环境变量注入，
  代码无硬编码密钥；LLM_BASE_URL 由运维控制，非用户输入，无 SSRF 面。
- 日志：无结构化日志，错误 detail 回显校验信息（不含密钥/路径外
  敏感数据）；/health 暴露行数与时间范围，属演示信息。
- 会话隔离：session_id 为 12 位 hex 随机，无用户绑定；仅存问题与
  intent，风险低，删除接口已纳入可选鉴权。

## 验证

`pytest tests/ -q` = 113 passed（审计前 106，新增 7 安全回归）。
未推 GitHub。
