# 第 1 步：核查层接入说明

本步新增 BERT 系 NLI 核查、数字比对和原文回溯，并为第 2 步的 MLP 准备好特征向量。
新模块放在 `backend/service/` 下，另外替换三个现有文件（见第 3 步）。

## 新增文件

| 文件 | 作用 |
| --- | --- |
| `text_utils.py` | 中英文分句、滑动窗口 |
| `nli_verifier.py` | NLI 判定（默认 `roberta-large-mnli`） |
| `numeric_check.py` | 数字、百分比、年份精确比对 |
| `source_fetcher.py` | 抓取 `source_url` 原文，检查 LLM 引用是否忠实于原文 |
| `verification_signals.py` | 串起以上模块，输出判定、置信度和特征向量 |
| `scripts/test_step1.py` | 冒烟测试 |
| `migrations/001_verification_signals.sql` | 数据库新增字段 |
| `practice/models.py`、`backend/service/evidence_search.py`、`backend/router/interface.py` | 替换现有文件 |

## 1. 安装依赖

```bash
pip install -r requirements.txt
```

## 2. 数据库迁移

```bash
mysql -u <user> -p <database> < migrations/001_verification_signals.sql
```

## 3. 替换三个现有文件

以下文件已按实际代码改好，直接覆盖即可：

| 文件 | 改动 |
| --- | --- |
| `practice/models.py` | Claim、Evidence 新增 Step 1 字段；合并重复 import |
| `backend/service/evidence_search.py` | LLM 检索后接入 `verify_claim`，失败时回退到 LLM 判定；修复模块顶层插入测试数据的 bug |
| `backend/router/interface.py` | 任务出错时标记为 `failed`，不再永远 pending；`/claims/{id}` 返回置信度和各项信号 |

`insert_claims_verdict.py` 不用改：`evidence_search` 返回的 verdict 已经是新的判定，它照常写回即可。

**前端注意**：任务状态现在多了一个 `failed`，轮询时遇到它要停止并提示用户。

建议在 `backend/main.py` 启动时预加载模型，避免第一个请求卡住：

```python
from backend.service.nli_verifier import NLIVerifier

@app.on_event("startup")
def warm_up():
    NLIVerifier.get()
```

## 4. 测试

```bash
python scripts/test_step1.py          # 数字比对，秒出结果
python scripts/test_step1.py --nli    # 加上 NLI 模型（首次会下载约 1.4 GB）
```

## 可选配置（环境变量）

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `NLI_MODEL_NAME` | `roberta-large-mnli` | 没有显卡嫌慢可换 `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`（需装 sentencepiece） |
| `NLI_BATCH_SIZE` | `8` | 显存或内存不足时调小 |
| `SOURCE_FETCH_TIMEOUT` | `10` | 抓取网页的超时秒数 |

## 已知限制

- 中文数字（如"百分之十八"）、数值区间、kg/km 等单位暂不解析。
- 证据里出现无关数字时，数字比对可能误报冲突。规则里已做缓解：只有 NLI 认为两段话在说同一件事时，数字冲突才会改判为 contradicts。第 2 步的 MLP 会进一步学习如何权衡。
- PDF 链接暂不抓取，第 4 步统一处理。
