# 第 2 步：MLP 判决聚合器（FNN）

用一个小型前馈神经网络汇总第 1 步的 13 维特征，输出最终判定和**校准过的置信度**。
训练好模型后，后端会自动改用 MLP；没有模型文件时，自动回退到第 1 步的规则。

## 文件清单

| 文件 | 状态 | 作用 |
| --- | --- | --- |
| `backend/service/verify_types.py` | 新增 | 特征名、标签等共享定义（不依赖 torch） |
| `backend/service/mlp_aggregator.py` | 新增 | MLP 模型定义与线上推理 |
| `backend/service/verification_signals.py` | 更新 | 拆出纯函数 `assemble_signals`，训练和线上共用；接入 MLP |
| `backend/service/nli_verifier.py` | 更新 | 新增批量打分 `verify_pairs`，加速构造训练数据 |
| `ml/build_training_data.py` | 新增 | 构造训练集 |
| `ml/train_mlp.py` | 新增 | 训练、校准、与基线对比评测 |
| `scripts/export_features.py` | 新增 | 导出真实运行数据，用于人工标注 |

第 1 步的其他文件不变，`evidence_search.py` 也不用改。

## 运行顺序

```bash
pip install -r requirements-step2.txt

# 1. 构造训练集（首次会下载 VitaminC 数据集）
python ml/build_training_data.py --n 6000

# 2. 训练
python ml/train_mlp.py

# 3. 重启后端，claim 的 verify_method 会从 rules 变成 mlp
```

第 1 步最耗时：约 1 万次 NLI 推理。有 NVIDIA 显卡几分钟就能跑完，纯 CPU 可能要半小时以上。
想先快速试一下流程，可以用 `--n 600`。

## 训练数据从哪来

用的是 VitaminC 数据集：基于维基百科修订记录的 claim / evidence 对，标注为支持、反驳或信息不足。
其中大量样本只改了一个数字或日期，正好是 NLI 最容易出错的地方。

但线上特征还依赖一些静态数据集里没有的东西，所以构造时做了模拟：

- **网页抓取失败**（默认 15%）：只能用 LLM 写的引用做 NLI。
- **LLM 编造引用**（默认 20%）：LLM 把 claim 原样当作"证据"，这正是我们想抓住的幻觉模式。
- **LLM 自己的判定**：默认 75% 正确。

特征计算和线上用的是同一套代码（`assemble_signals` 和 `build_features`），保证训练和推理不会不一致。

## 输出怎么看

训练结束会打印类似这样的结果，同时保存到 `ml/reports/mlp_report.json`：

```
method              n  accuracy  macro_F1
mlp               900     0.xxx     0.xxx
step1_rules       900     0.xxx     0.xxx
nli_only          900     0.xxx     0.xxx
llm_only          900     0.xxx     0.xxx

confidence threshold -> share decided by MLP / accuracy on those / share sent to LLM
  >= 0.7:  xx%  /  0.xxx  /  xx%
```

- **方法对比表**：MLP 和三个基线的准确率与 macro-F1。这是汇报里"MLP 为什么有用"的直接证据。
- **置信度覆盖表**：第 3 步要用。选一个阈值，高于它由 MLP 直接判定，低于它交给 LLM 复核。
  表里能看到每个阈值下 MLP 处理了多少、准确率多少、有多少要花钱调 LLM。

注意：合成测试集上的 `llm_only` 是模拟值，不能当作真实对比。真实对比要看下一节。

## 用真实数据微调（同时得到真实评测集）

```bash
# 1. 用系统跑一批文本后，导出结果
python scripts/export_features.py

# 2. 打开 ml/data/real_to_label.csv，填写 label 列：
#    supports = claim 为真，contradicts = claim 为假，neutral = 无法判断
#    另存为 ml/data/labeled_real.csv（Excel 里选 "CSV UTF-8" 格式）

# 3. 加入真实数据重新训练
python ml/train_mlp.py --extra-csv ml/data/labeled_real.csv
```

这份标注数据有两个用处：一是让 MLP 适应真实分布；二是作为**汇报里最有说服力的评测集**，
因为 `llm_relation` 列就是 Kevin 原版纯 LLM 方案的判定，可以直接和 MLP 对比。
三个人各标 50～100 条就够用。

## 环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `VERDICT_BACKEND` | `auto` | `auto`：有模型用 MLP，否则用规则；`rules`：强制用规则，便于做对比实验 |
| `VERDICT_MLP_PATH` | `backend/models/verdict_mlp.pt` | 模型文件位置 |

## Git 提交建议

- `backend/models/verdict_mlp.pt` 只有几十 KB，建议提交，组员拉代码后不用重新训练就能用。
- `ml/reports/mlp_report.json` 也提交，汇报数据都在里面。
