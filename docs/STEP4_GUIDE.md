# 第 4 步：RAG 文档模式

上传文档后，可以针对这份文档核查文本，也可以向文档提问，让 LLM 回答后自动核查回答。

## 新增依赖

追加到 `requirements.txt` 并安装：

```
sentence-transformers
pypdf
python-multipart
python-docx
```

`python-multipart` 是 FastAPI 接收文件上传必需的，漏装会导致启动时报错。

## 数据库

```powershell
python scripts\setup_db.py
```

会自动新建 `document`、`document_chunk` 两张表，并给旧表补上 `document_id`、`chunk_id`、`page` 字段。

## 必须重新训练 MLP

这一步新增了特征 `llm_available`，旧模型的特征数量对不上，后端会自动回退到规则判定，直到重新训练：

```powershell
python ml\build_training_data.py --n 6000
python ml\train_mlp.py
```

## 新接口

| 接口 | 作用 |
| --- | --- |
| `POST /api/documents` | 上传文件（PDF、TXT、MD、DOCX，最大 20 MB），返回 `document_id` |
| `GET /api/documents` | 列出已上传的文档 |
| `POST /api/verify` | 新增可选参数 `document_id`：传了就用文档做证据，不传就照旧联网搜索 |
| `POST /api/ask` | 针对文档提问，回答后自动核查，返回回答和 `task_id` |

`/api/ask` 的请求体：

```json
{"document_id": 1, "question": "How much did revenue grow in 2025?", "mode": "rag"}
```

`mode` 有两种：

- `rag`：先从文档检索相关段落，LLM 根据段落回答。回答应该基本都能被文档支持。
- `closed_book`：不给 LLM 看文档，让它凭印象回答。很容易编造数字，核查时会大片标红。

## 演示建议

1. 上传一份上市公司年报 PDF（选文字版，扫描版没有文字层，需要先 OCR）。
2. 同一个问题分别用 `closed_book` 和 `rag` 各问一次。
3. 并排展示两次的核查结果：closed_book 的回答里编造的数字被标为 contradicts，rag 的回答大部分是 supports。

这是整个项目最直观的演示：同一个问题，有没有依据文档，幻觉程度差别一目了然，而系统都能准确地指出来。

## 工作原理

- **切块**：按句子拼成约 700 字符的块，相邻块重叠一句，避免一个事实被切断在两块之间。PDF 会保留页码。
- **两阶段检索**：先用 embedding 余弦相似度从所有块里粗筛出 20 块，再用 cross-encoder 精排取前 3 块。cross-encoder 同时读 claim 和段落，比单独比较两个向量准得多，但速度慢，不适合对每一块都跑，所以分两步。
- **核查**：文档块本身就是原文，不需要抓网页，`quote_match` 固定为 1；也没有检索环节的 LLM 判定，`llm_available` 为 0。后面的 NLI、数字比对、MLP、LLM 复核和网页模式完全一样。

## 已知限制

- 默认的 embedding、re-ranker 和 NLI 模型都只适合英文文档。
- 扫描版 PDF 没有文字层，会被拒绝。
- 换了 `EMBEDDING_MODEL` 之后，之前上传的文档需要重新上传。