# Verity：AI 输出可信度核查系统

CSYE 7380 Final Project

Verity 检查一段 AI 生成的文字里，哪些说法有依据、哪些是编造的。它把文字拆成一条条事实性陈述（claim），为每条 claim 找证据（来自网络，或来自你上传的文档），判断证据是支持、反驳还是不足以判断，并为错误的说法给出修正。

例如输入 "Python was first released in 1999 by Guido van Rossum."，Verity 会找到维基百科等来源，判定这句话被反驳（实际是 1991 年），并给出修正句 "Python was first released in 1991 by Guido van Rossum."。

## 目录

1. [快速开始](#1-快速开始)
2. [怎么使用](#2-怎么使用)
3. [系统如何工作](#3-系统如何工作)
4. [代码结构](#4-代码结构)
5. [数据库](#5-数据库)
6. [接口一览](#6-接口一览)
7. [配置项](#7-配置项)
8. [MLP 训练与评测](#8-mlp-训练与评测)
9. [常见问题](#9-常见问题)
10. [团队协作约定](#10-团队协作约定)
11. [已知限制](#11-已知限制)

---

## 1. 快速开始

以下命令以 Windows PowerShell 为准，都在仓库根目录执行。第一次完整配置大约需要 30 分钟，主要花在下载依赖和模型上。

### 1.1 准备软件

- **Python 3.10 或以上**：`models.py` 用到了 3.10 的类型写法。
- **MySQL 8**：从 MySQL 官网下载 "MySQL Installer for Windows"，安装 Server（顺便装上 MySQL Workbench 方便查看数据），端口保持 3306，勾选开机自动启动服务。
- **OpenAI API key**：在 OpenAI 后台创建，建议同时设置每月消费上限。

### 1.2 安装依赖

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # 如提示禁止运行脚本，先执行：Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
```

有 NVIDIA 显卡的话，建议换成显卡版 PyTorch，核查速度会快一倍左右，见 [9.6](#96-想用显卡加速)。

### 1.3 配置 API key 和数据库

```powershell
setx OPENAI_API_KEY "sk-你的key"
```

`setx` 只对新打开的终端生效。**如果用 VS Code，要把 VS Code 整个关掉重开**，只开新的终端标签页是不够的。

然后打开 `practice/database.py`，把连接串改成你本机 MySQL 的用户名、密码和库名：

```python
DATABASE_URL = "mysql+pymysql://root:你的密码@localhost:3306/ai_auditing_system"
```

库不存在也没关系，下一步会自动创建。

### 1.4 建库建表

```powershell
python scripts\setup_db.py
```

这个脚本会创建数据库、所有表，并执行 `migrations/` 下的全部迁移。重复运行是安全的。

### 1.5 自检

```powershell
python scripts\check_setup.py
```

逐项检查 Python、依赖、API key、显卡、数据库、MLP 模型和前端页面。每一项不通过都会给出修复方法。全部显示 `[OK]` 或 `[--]`（可选项）后再继续。

### 1.6 启动

```powershell
uvicorn backend.main:app --reload
```

浏览器打开 **http://127.0.0.1:8000/app/verity.html** 就能使用。接口测试页面在 http://127.0.0.1:8000/docs 。

第一次核查时会下载 NLI 模型（约 1.4 GB），第一次上传文档时会下载检索模型（约 200 MB），之后就不用了。

### 1.7 端到端测试

保持后端运行，另开一个终端（同样先激活 `.venv`）：

```powershell
python scripts\smoke_test.py
```

它会上传示例年报，核查一段埋了一处错误的文本，并对照标准答案检查结果。看到 `All verdicts as expected.` 就说明整个系统都正常。

---

## 2. 怎么使用

### 2.1 网页

**Check text**：粘贴一段文字，选择拿什么核查：

- **The web**：每条 claim 都联网搜索证据。适合核查任何话题，4 条 claim 大约 30 秒。
- **The selected document**：只用你上传的文档作为证据。检查 AI 的回答是否忠于某份资料，速度快得多。

**Ask a document**：针对已上传的文档提问，系统先生成回答，再自动核查这个回答。

- **Answer from the document**：RAG 模式，先从文档检索相关段落，再据此回答。回答应该基本都能通过核查。
- **Answer with two planted errors**：先生成正确答案，再故意改错两处，并列出改了哪里（点 "Show the planted errors" 查看）。演示时用来证明系统能抓出错误。

**结果怎么看**：绿色是有证据支持；红色加波浪线是被证据反驳，旁边红色手写字是修正；黄色虚线是证据不足。点任意一处标色的句子，右侧会显示判定理由、置信度、证据原文，展开每条证据还能看到 NLI 概率等核查信号。

### 2.2 示例数据

`samples/` 下有一份**虚构**公司 Lumora Robotics 的年报和配套测试用例。所有数字都是编的，所以能准确判断系统的结果对不对。`samples/Lumora_test_cases.md` 列出了关键事实、问答测试问题，以及 4 段埋了不同类型错误的文本及其预期结果。

---

## 3. 系统如何工作

### 3.1 整体流程

```mermaid
flowchart TD
    A[输入文字] --> B["1. 提取 claim<br/>LLM"]
    B --> C{证据来源}
    C -->|网络| D["2a. 联网搜索<br/>LLM + web search"]
    C -->|文档| E["2b. 文档检索<br/>embedding 粗筛 + cross-encoder 精排"]
    D --> F["3. 核查信号<br/>抓取原网页、NLI、数字比对"]
    E --> F
    F --> G["4. 综合判决<br/>MLP"]
    G -->|置信度高| I[写入数据库]
    G -->|置信度低或判为反驳| H["5. 复核与修正<br/>LLM，只读原文"]
    H --> I
    I --> J[网页展示]
```

多条 claim 之间互不依赖，第 2 到 5 步是**并行**处理的。

### 3.2 每一步在做什么

**1. 提取 claim**（`ai_output_claims.py`、`claims_Process.py`）
LLM 把文字拆成只含一个事实、能独立理解的陈述，代词会被替换成具体名称。只提取值得核查（check-worthy）的内容，AI 对自己的描述、观点、建议、假设、公式都会被排除。每条 claim 还会记录它在原文中的起止位置，供网页标色使用。

**2a. 联网搜索**（`llm_websearch.py`）
LLM 调用 web search，为每条 claim 返回最多 3 个来源，每个来源附带一段**逐字摘录**的原文，以及 LLM 自己的判断。

**2b. 文档检索**（`doc_store.py`）
上传的文档被切成约 700 字符的块并生成向量。检索时先用余弦相似度从所有块里粗筛 20 块，再用 cross-encoder 精排取前 3 块。cross-encoder 同时阅读 claim 和段落，比单独比较两个向量准确得多，但速度慢，所以分两步。

**3. 核查信号**（`verification_signals.py` 及其调用的模块）
- **回溯原网页**（`source_fetcher.py`）：重新抓取来源网页，检查 LLM 的摘录是否真的出自原文。这一步解决了"用 AI 生成的证据去核查 AI"的循环问题。
- **NLI**（`nli_verifier.py`）：RoBERTa-large-MNLI 判断证据段落与 claim 的关系是蕴含、中立还是矛盾。
- **数字比对**（`numeric_check.py`）：NLI 对数字不敏感，"增长 18%" 和 "增长 12%" 常被误判为蕴含。这里用规则精确比对数字、百分比、年份和日期，支持 million、亿等单位换算和四舍五入。

**4. 综合判决**（`mlp_aggregator.py`）
一个小型前馈网络把 14 维特征（NLI 概率、引用忠实度、数字比对结果、LLM 的判断等）综合成最终判定和**经过校准的置信度**。单一信号都不够可靠，MLP 学习如何权衡它们。没有训练好的模型时，自动回退到手写规则。

**5. 复核与修正**（`llm_review.py`）
只在值得的时候调用 LLM：MLP 置信度低于 0.7 时重新判断；判定为反驳时生成修正句。LLM 只能看到第 3 步得到的原文段落，被要求不得使用自身知识，并且把网页内容视为数据而非指令（防止提示词注入）。

### 3.3 和课程主题的对应

| 课程主题 | 在项目中的用途 |
| --- | --- |
| **LLMs** | 提取 claim、联网搜索证据、复核与修正、文档问答 |
| **Transformer（Encoder）** | RoBERTa NLI 判定支持关系；MiniLM embedding 做文档检索；cross-encoder 精排 |
| **FNN** | MLP 判决聚合器 |

### 3.4 几个关键设计

- **级联（cascade）**：便宜的专用模型处理大部分 claim，昂贵的 LLM 只处理难例。`ml/reports/mlp_report.json` 里的覆盖表展示了不同阈值下准确率和 LLM 调用比例的权衡。
- **训练与推理共用同一套特征代码**：`assemble_signals()` 是纯函数，构造训练数据和线上推理调用的是它，避免两边特征算法不一致。
- **每一步都有兜底**：检索失败、核查失败、复核失败都只影响当前这条 claim，任务不会整体失败。

---

## 4. 代码结构

```
├── backend/
│   ├── main.py                    FastAPI 入口；在 /app 下挂载网页
│   ├── router/interface.py        所有 /api 接口；后台任务的总流程
│   ├── service/                   业务逻辑，见下表
│   ├── vo/obj.py                  Pydantic 请求/返回对象
│   └── models/verdict_mlp.pt      训练好的 MLP（已提交，拉代码即可用）
├── practice/
│   ├── database.py                数据库连接串
│   └── models.py                  SQLAlchemy 表定义
├── frontend/verity.html           网页（单文件，HTML + CSS + JS）
├── migrations/                    数据库迁移 SQL，由 setup_db.py 按顺序执行
├── ml/
│   ├── build_training_data.py     构造 MLP 训练集
│   ├── train_mlp.py               训练、校准、与基线对比
│   └── reports/mlp_report.json    最近一次训练的评测结果
├── scripts/
│   ├── setup_db.py                建库、建表、迁移
│   ├── check_setup.py             环境自检
│   ├── smoke_test.py              端到端测试
│   ├── export_features.py         导出真实运行数据，用于人工标注
│   └── test_step1.py              数字比对和 NLI 的单元测试
├── samples/                       虚构年报和测试用例
└── docs/                          开发过程中各步骤的说明（以本 README 为准）
```

### 4.1 `backend/service/` 文件说明

按流程顺序排列：

| 文件 | 作用 |
| --- | --- |
| `ai_output_claims.py` | 用 LLM 提取 claim（函数名 `ai` 沿用原版） |
| `claims_Process.py` | 保存 claim 并计算它在原文中的位置 |
| `evidence_search.py` | **核心调度**：对每条 claim 并行执行检索、核查、复核，最后统一写库 |
| `llm_websearch.py` | 联网搜索证据 |
| `doc_parsing.py` | 把 PDF、TXT、MD、DOCX 解析成逐页文本 |
| `doc_store.py` | 文档切块、生成向量、两阶段检索 |
| `verification_signals.py` | 计算核查信号和特征，调用 MLP 得出判定 |
| `source_fetcher.py` | 抓取来源网页（含 PDF），定位 LLM 摘录在原文中的位置 |
| `nli_verifier.py` | NLI 模型 |
| `numeric_check.py` | 数字、百分比、年份、日期比对 |
| `mlp_aggregator.py` | MLP 模型定义与推理 |
| `llm_review.py` | LLM 复核与修正 |
| `rag_answer.py` | 文档问答的三种模式 |
| `llm_config.py` | 所有 LLM 调用的公共设置（推理强度） |
| `verify_types.py` | 共享的标签、特征名和数据类型 |
| `text_utils.py` | 分句、滑动窗口、在原文中定位句子 |
| `insert_database_taskid.py`、`get_text_by_id.py`、`insert_claims_verdict.py`、`update_task_status.py` | 原版的数据库操作：建任务、读文本、写判定、标记完成 |

每个文件开头都有英文说明，写了它为什么存在、怎么工作以及可配置项，读代码时建议先看这部分。

### 4.2 读代码的推荐顺序

1. `backend/router/interface.py` 的 `process_verification()`：一个任务从头到尾经过哪些步骤。
2. `backend/service/evidence_search.py` 的 `_check_claim()`：一条 claim 的完整处理过程。
3. `backend/service/verification_signals.py`：信号怎么计算、特征怎么组合、MLP 怎么介入。
4. 再按兴趣看各个模型模块。

---

## 5. 数据库

| 表 | 内容 | 主要字段 |
| --- | --- | --- |
| `verification_task` | 一次核查任务 | `original_text`、`status`（pending / completed / failed）、`document_id`、`summary` |
| `claim` | 任务中的每条 claim | `verdict`、`confidence_score`、`verify_method`、`mlp_verdict`、`explanation`、`correction`、`start_offset`、`end_offset`、`features` |
| `evidence` | 每条 claim 的证据 | `source_title`、`source_url`、`evidence_text`、`relation`、`llm_relation`、`source_passage`、`quote_match`、NLI 三类概率、`numeric_status`、`chunk_id`、`page` |
| `document` | 上传的文档 | `filename`、`n_pages`、`n_chunks`、`embed_model` |
| `document_chunk` | 文档切块 | `text`、`page`、`embedding`（float32 向量） |

`verify_method` 的取值：`mlp`（MLP 判定）、`llm_review`（LLM 复核后的判定）、`rules`（没有 MLP 模型时的规则判定）、`no_evidence`（没找到证据）、`llm`（核查层出错，回退到搜索时 LLM 的判断）。

修改表结构时：在 `practice/models.py` 改模型，同时在 `migrations/` 新增一个带编号的 SQL 文件（如 `004_xxx.sql`），组员拉代码后运行 `setup_db.py` 即可同步。

---

## 6. 接口一览

完整的请求和返回格式可以在 http://127.0.0.1:8000/docs 查看并直接调用。

| 接口 | 作用 |
| --- | --- |
| `POST /api/verify` | 提交文字核查，返回 `task_id`。可选参数 `document_id`：传了就用文档做证据 |
| `GET /api/verify/{task_id}` | 查询任务。完成后返回每条 claim 的判定、置信度、修正句和在原文中的位置 |
| `GET /api/claims/{claim_id}` | 单条 claim 的详情，包括全部证据和核查信号 |
| `GET /api/history` | 历史任务列表 |
| `POST /api/documents` | 上传文档（PDF、TXT、MD、DOCX，最大 20 MB） |
| `GET /api/documents` | 已上传的文档 |
| `POST /api/ask` | 对文档提问并自动核查回答，`mode` 可选 `rag`、`perturbed`、`closed_book` |

---

## 7. 配置项

都是环境变量，不设置就用默认值。临时修改可以在启动后端前执行，例如 `$env:REVIEW_THRESHOLD="0.6"`，只对当前终端有效。

| 变量 | 默认值 | 作用 |
| --- | --- | --- |
| `OPENAI_API_KEY` | 无 | 必填 |
| `REVIEW_THRESHOLD` | `0.7` | MLP 置信度低于此值时交给 LLM 复核。调低更快更省钱，调高更准 |
| `REVIEW_ENABLED` | `1` | 设为 `0` 关闭 LLM 复核，用于对比实验 |
| `VERDICT_BACKEND` | `auto` | `rules` 强制用规则判定，用于对比实验 |
| `VERIFY_WORKERS` | `4` | 同时处理的 claim 数 |
| `LLM_REASONING_EFFORT` | `low` | LLM 推理强度；设为空值则使用模型默认值 |
| `MAX_EVIDENCE` | `3` | 联网搜索时每条 claim 的来源数 |
| `MAX_DOC_EVIDENCE` | `3` | 文档模式下每条 claim 的证据段数 |
| `CLAIM_MODEL`、`EVIDENCE_MODEL`、`REVIEW_MODEL`、`ANSWER_MODEL` | `gpt-5-mini` | 各环节使用的 LLM |
| `NLI_MODEL_NAME` | `roberta-large-mnli` | 换模型后需要重新训练 MLP |
| `EMBEDDING_MODEL`、`RERANK_MODEL` | MiniLM 系列 | 换模型后需要重新上传文档 |
| `MAX_UPLOAD_MB` | `20` | 上传文件大小上限 |

---

## 8. MLP 训练与评测

仓库里已经有训练好的模型，**正常使用不需要重新训练**。以下情况需要重新训练：修改了特征（`verify_types.py` 里的 `FEATURE_NAMES`）、换了 NLI 模型、或者加入了新的标注数据。

### 8.1 用公开数据训练

```powershell
python ml\build_training_data.py --n 6000     # 构造训练集，CPU 约半小时，显卡几分钟
python ml\train_mlp.py                         # 训练并输出对比结果
```

训练数据来自 VitaminC 数据集（维基百科的 claim 与证据，大量样本只改了一个数字或日期）。线上的一些条件是静态数据集里没有的，比如网页抓取失败、LLM 编造引用、文档模式，这些都做了模拟，具体见 `build_training_data.py` 开头的说明。

训练结束会打印两张表：MLP 与三个基线（规则、纯 NLI、纯 LLM）的准确率对比，以及不同置信度阈值下 MLP 直接处理的比例、准确率和需要调用 LLM 的比例。

### 8.2 用真实数据微调和评测

合成数据上的指标偏乐观，汇报中最有说服力的是真实数据：

```powershell
python scripts\export_features.py              # 导出系统跑过的 claim
```

打开 `ml/data/real_to_label.csv`，填写 `label` 列（`supports` 为真，`contradicts` 为假，`neutral` 为无法判断），另存为 `ml/data/labeled_real.csv`。**用 Excel 编辑时要选 "CSV UTF-8" 格式保存**。然后：

```powershell
python ml\train_mlp.py --extra-csv ml\data\labeled_real.csv
```

输出里的 "real pipeline output" 一节就是真实评测结果，其中 `llm_only` 是原版纯 LLM 方案的表现，可以直接和 MLP 对比。

---

## 9. 常见问题

### 9.1 启动时报 `Missing credentials ... OPENAI_API_KEY`

当前终端读不到 key。执行 `echo $env:OPENAI_API_KEY` 确认。用了 `setx` 之后要关掉 VS Code 整个重开。临时办法：在当前终端执行 `$env:OPENAI_API_KEY="sk-..."` 后再启动。

### 9.2 `Can't connect to MySQL server` 或 `由于目标计算机积极拒绝`

MySQL 服务没启动或没安装。运行 `Get-Service *mysql*` 查看：状态为 Stopped 时，用管理员 PowerShell 执行 `Start-Service MySQL80`（以列出的服务名为准）；什么都没列出说明还没安装。

### 9.3 `mysql` 命令找不到 / PowerShell 不支持 `<`

不需要用 mysql 命令行，所有数据库操作都通过 `python scripts\setup_db.py` 完成。

### 9.4 任务一直是 pending

- 第一次核查要下载模型，可能需要几分钟，看终端有没有在输出。
- `--reload` 模式下，任务运行期间修改了 `.py` 文件，服务会自动重启，正在运行的任务被中断，状态会永远停在 pending，重新提交即可。
- 任务出错会变成 `failed`，终端会打印 `Verification task N failed` 和详细错误。

### 9.5 判定方式一直是 `rules`，不是 `mlp`

MLP 模型文件不存在，或者特征和代码对不上（终端会提示 `trained on a different feature set`）。按第 8.1 节重新训练。

### 9.6 想用显卡加速

1. `nvidia-smi` 确认有 NVIDIA 显卡，记下右上角的 CUDA Version。
2. `pip uninstall torch -y`
3. 到 pytorch.org 首页的安装选择器，选 Windows、Pip、不高于上面版本号的 CUDA，复制生成的命令安装。
4. `python -c "import torch; print(torch.cuda.is_available())"` 输出 `True` 即可。代码不用改，模型会自动使用显卡。

### 9.7 网页打不开（`{"detail":"Not Found"}`）

确认 `frontend/verity.html` 存在，并且 `backend/main.py` 里在 `app.include_router(...)` 之后有：

```python
from fastapi.staticfiles import StaticFiles
app.mount("/app", StaticFiles(directory="frontend", html=True), name="frontend")
```

### 9.8 C 盘空间不够

模型默认下载到 `C:\Users\你的用户名\.cache\huggingface`。执行 `setx HF_HOME "D:\hf_cache"` 并重开终端，可以换到其他盘。

### 9.9 中文乱码或 `UnicodeEncodeError`

执行 `setx PYTHONUTF8 1` 并重开终端。

### 9.10 想看每一步花了多少时间

`backend/main.py` 开头有 `logging.basicConfig(level=logging.INFO, ...)`，终端会打印每条 claim 的耗时，例如 `Claim 50 checked in 27.9s (retrieve 19.3s, verify 4.4s, review 4.3s)`。联网搜索通常占大头，这是 OpenAI API 本身的速度。

---

## 10. 团队协作约定

- **在分支上开发**，测试通过后再通过 Pull Request 合并到 main。
- **不要提交** `.venv/`、`__pycache__/`、`ml/data/*.csv`（已写进 `.gitignore`）。
- **不要把 API key 写进代码**，所有代码都从环境变量读取。
- **改表结构要同时加迁移文件**，见第 5 节。
- **改了特征要重新训练并提交新模型**，否则其他人拉代码后会回退到规则判定。

---

## 11. 已知限制

- NLI、embedding 和 re-ranker 默认都是英文模型，中文文本的效果没有保证。
- 扫描版 PDF 没有文字层，需要先 OCR。
- 联网模式下，一条 claim 的检索就要 20 秒左右，速度受 OpenAI API 限制。
- 较新的模型在 `closed_book` 模式下倾向于拒绝回答，演示时建议用 `perturbed` 模式。
- MLP 主要用合成数据训练，文档模式下置信度偏低、交给 LLM 复核的比例偏高。加入真实标注数据后会改善。
- 数据库连接串目前写在 `practice/database.py` 里，部署到公共环境前应改为从环境变量读取。