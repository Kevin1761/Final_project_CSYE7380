# Final_project_CSYE7380

Verity 是一个基于 FastAPI、MySQL 和 OpenAI API 的事实核查后端，并提供一个静态 HTML 前端。用户提交文本后，后端提取可核查的 claim、搜索相关证据并生成判断，结果保存到数据库。

## 架构

```text
frontend/verity_frontend_new_and_history.html
        │ HTTP (http://127.0.0.1:8000/api)
        ▼
backend/main.py  ── FastAPI 应用、CORS、路由注册
        │
backend/router/interface.py  ── API 路由、后台任务编排
        ├── backend/service/ai_output_claims.py ── OpenAI：从文本提取 claims
        ├── backend/service/llm_websearch.py ── OpenAI Responses API + web_search：检索证据
        ├── backend/service/claims_Process.py ── 创建 claim 记录
        ├── backend/service/evidence_search.py ── 保存证据并生成 verdict
        ├── backend/service/insert_claims_verdict.py ── 回写 claim 判断
        └── backend/service/update_task_status.py ── 更新任务状态
                 │
                 ▼
practice/database.py ── SQLAlchemy engine / session
practice/models.py   ── verification_task、claim、evidence 数据模型
                 │
                 ▼
               MySQL
```

`POST /api/verify` 会先把原文写入数据库并立即返回任务 ID，核查流程通过 FastAPI `BackgroundTasks` 在后台执行。客户端可轮询 `GET /api/verify/{task_id}`；任务完成后响应包含原文和 claims。前端开发地址 `http://127.0.0.1:5500` 已配置在 CORS 白名单中。

主要代码位置：

- `backend/main.py`：创建 FastAPI app、CORS 和 `/api` 路由。
- `backend/router/interface.py`：API 定义及任务处理入口。
- `backend/vo/obj.py`：Pydantic 请求/LLM 结构化结果模型。
- `backend/service/`：LLM 调用、claim/evidence 持久化和查询逻辑。
- `practice/models.py`、`practice/database.py`：SQLAlchemy 数据模型和数据库连接。
- `frontend/verity_frontend_new_and_history.html`：单页前端，API base URL 为 `http://127.0.0.1:8000/api`。

## 启动

在项目根目录运行后端：

```powershell
uvicorn backend.main:app --reload
```

FastAPI 交互式 API 文档：`http://127.0.0.1:8000/docs`。

运行前需配置 MySQL 连接（当前连接串在 `practice/database.py` 的 `DATABASE_URL` 中定义）以及 OpenAI API key。请不要把实际密钥提交到 Git。

## API 文档

默认地址：`http://127.0.0.1:8000`。`/api` 前缀适用于下表 API。

### `POST /api/verify`

提交一段待核查文本，HTTP 状态码为 `202`。

请求：

```json
{
  "original_text": "Python was first released in 1991."
}
```

响应：

```json
{
  "task_id": 123,
  "status": "pending"
}
```

请求字段 `original_text`：必填字符串。响应中的 `task_id` 用于查询任务；当前后台任务状态主要是 `pending` 和 `completed`。

### `GET /api/verify/{task_id}`

查询任务状态。`task_id` 为路径中的整数。

任务未完成时：

```json
{
  "task_id": 123,
  "status": "pending"
}
```

任务完成时：

```json
{
  "task_id": 123,
  "status": "completed",
  "text": "Python was first released in 1991.",
  "claims": [
    {
      "claim_id": 456,
      "claim_text": "Python was first released in 1991.",
      "verdict": "supports"
    }
  ]
}
```

不存在的任务返回 `404`，detail 为 `Task not found`。`claims` 项的 `verdict` 由证据检索结果的 relation 写入。

### `GET /api/claims/{claim_id}`

查询单个 claim 及其证据。`claim_id` 为路径中的整数。

响应：

```json
{
  "claim_id": 456,
  "claim_text": "Python was first released in 1991.",
  "verdict": "supports",
  "evidences": [
    {
      "evidence_id": 789,
      "source_title": "Example source",
      "source_url": "https://example.com/source",
      "evidence_text": "Relevant excerpt from the source.",
      "relation": "supports"
    }
  ]
}
```

证据字段 `source_title`、`source_url` 和 `relation` 在数据库模型中允许为空。不存在的 claim 返回 `404`，detail 为 `Claim not found`。

### `GET /api/history`

返回所有核查任务，按创建时间倒序：

```json
[
  {
    "task_id": 123,
    "original_text": "Python was first released in 1991.",
    "status": "completed",
    "created_at": "2026-11-29T12:00:00"
  }
]
```

### `POST /api/verifyResult`

当前为未完成的占位接口。请求模型要求整数 `task_Id`，现有实现固定返回 `0`；不应作为实际结果查询接口使用。

### `GET /fastapi`

简单服务检查接口，响应为 `{"message":"Hello FastAPI!"}`。

## 数据字段

以下字段对应 `practice/models.py` 中的 SQLAlchemy 模型。主键及外键均为整数类型。

### `verification_task`：一次核查任务

| 字段 | 类型 | 说明 |
|---|---|---|
| `task_id` | BigInteger，主键，自增 | 任务 ID |
| `original_text` | Text，非空 | 用户提交的原文 |
| `status` | String(20)，非空，默认 `pending` | 当前任务状态 |
| `summary` | Text，可空 | 任务摘要；当前 API 流程未填充 |
| `created_at` | DateTime，非空，默认当前时间 | 创建时间 |
| `completed_at` | DateTime，可空 | 完成时间；当前流程未填充 |

### `claim`：从原文抽取的可核查陈述

| 字段 | 类型 | 说明 |
|---|---|---|
| `claim_id` | BigInteger，主键，自增 | Claim ID |
| `task_id` | BigInteger，外键 → `verification_task.task_id`，非空 | 所属任务 |
| `claim_text` | Text，非空 | 陈述内容 |
| `verdict` | String(30)，可空 | 核查判断，如 `supports`、`contradicts` 或 `neutral` |
| `confidence_score` | Float，可空 | 置信度；当前流程未填充 |
| `correction` | Text，可空 | 修正建议；当前流程未填充 |
| `start_offset` | Integer，可空 | 原文起始位置；当前流程未填充 |
| `end_offset` | Integer，可空 | 原文结束位置；当前流程未填充 |

### `evidence`：支持 claim 判断的来源材料

| 字段 | 类型 | 说明 |
|---|---|---|
| `evidence_id` | BigInteger，主键，自增 | Evidence ID |
| `claim_id` | BigInteger，外键 → `claim.claim_id`，非空 | 所属 claim |
| `source_title` | String(255)，可空 | 来源标题 |
| `source_url` | Text，可空 | 来源链接 |
| `evidence_text` | Text，非空 | 相关证据摘录 |
| `relation` | String(30)，可空 | 证据与 claim 的关系：`supports`、`contradicts` 或 `neutral` |
| `retrieved_at` | DateTime，非空，默认当前时间 | 证据记录时间 |

`User` 模型目前不参与核查 API 流程。

## 修改 LLM API Key

项目通过 OpenAI Python SDK 的 `OpenAI()` 客户端读取进程环境变量 `OPENAI_API_KEY`；不要把 key 写入源码或 README。

Windows PowerShell 中为当前终端临时设置：

```powershell
$env:OPENAI_API_KEY = "你的新 API key"
uvicorn backend.main:app --reload
```

为当前 Windows 用户持久设置（新开终端后生效）：

```powershell
[Environment]::SetEnvironmentVariable("OPENAI_API_KEY", "你的新 API key", "User")
```

然后重新打开终端并重启后端。若 key 无效或已更换，只需更新该环境变量并重启服务。当前模型名称 `gpt-5-mini` 分别写在 `backend/service/ai_output_claims.py` 和 `backend/service/llm_websearch.py`；更换模型时需同时检查这两个调用点。若 key 曾经意外提交到仓库，应先在 OpenAI 平台撤销并重新生成，再更新本机环境变量。
