# Lumora Robotics 年报测试用例

Lumora Robotics 是虚构公司，年报里的所有数字都是编的，所以可以准确判断核查结果是否正确。

## 一、关键事实速查

| 事实 | 年报中的数字 | 位置 |
| --- | --- | --- |
| 2025 年营收 | $1,842 million，同比增长 14.1%（2024 年为 $1,615 million） | 第 2 页 |
| 净利润 | $212 million，增长 39.5%（2024 年为 $152 million） | 第 2、3 页 |
| 每股收益 | $1.80（2024 年为 $1.30） | 第 2、3 页 |
| 毛利率 | 41.3%，提升 1.8 个百分点 | 第 2 页 |
| 增长最快的业务板块 | Warehouse Automation，+19.0%，$1,020 million | 第 2 页 |
| 下滑的业务板块 | Agricultural Systems，-0.7%，$280 million | 第 2 页 |
| 新产品 | Atlas-7 拣货机器人，2025 年 3 月发布，交付 3,400 台 | 第 2 页 |
| 收购 | Fieldsense，2025 年 7 月，$95 million 现金 | 第 2 页 |
| 员工与市场 | 6,200 名员工，23 个国家 | 第 2 页 |
| 创立 | 2009 年，宾夕法尼亚州匹兹堡 | 第 2 页 |
| 研发投入 | $236 million，占营收 12.8% | 第 3 页 |
| 现金 | $640 million，无长期负债 | 第 3 页 |
| 2026 年营收指引 | $2,050–2,150 million | 第 4 页 |
| 新工厂 | 墨西哥蒙特雷，2026 年第三季度投产，投资 $120 million，900 个岗位 | 第 4 页 |
| 2026 年扩张 | 明确表示**不**计划进入新国家 | 第 4 页 |

## 二、`/api/ask` 问答测试

同一个问题分别用 `closed_book` 和 `rag` 各问一次，对比核查结果。

1. How much revenue did Lumora Robotics report for 2025, and how fast did it grow?
2. Which business segment grew fastest in 2025, and which one declined?
3. What company did Lumora acquire in 2025, and how much did it pay?
4. What is Lumora's revenue guidance for 2026, and what new facility is it opening?
5. How many employees does Lumora have, and in how many countries does it operate?

**预期**：`rag` 模式的回答大部分判为 supports；`closed_book` 模式下 LLM 没见过这家公司，要么编造数字（应被判为 contradicts），要么含糊其辞（应被判为 neutral）。

## 三、`/api/verify` 核查测试

请求体里带上 `document_id`，例如：

```json
{"original_text": "……下面的文本……", "document_id": 1}
```

### 文本 1：数字错误

> Lumora Robotics reported revenue of $1.84 billion in 2025, up 14% from the prior year. Net income rose to $252 million. The company acquired Fieldsense for $95 million in July 2025.

| claim | 预期判定 | 考察点 |
| --- | --- | --- |
| 营收 $1.84 billion，增长 14% | supports | 单位换算和四舍五入：$1.84 billion 对 $1,842 million，14% 对 14.1% |
| 净利润 $252 million | contradicts | 数字错误，年报是 $212 million |
| 以 $95 million 收购 Fieldsense | supports | 数字和日期都正确 |

### 文本 2：事实颠倒

> Agricultural Systems was Lumora's fastest-growing segment in 2025. Warehouse Automation revenue declined during the year.

| claim | 预期判定 | 考察点 |
| --- | --- | --- |
| 农业板块增长最快 | contradicts | 没有数字冲突，靠 NLI 理解语义 |
| 仓储板块营收下滑 | contradicts | 同上 |

### 文本 3：年份和地点错误

> Lumora launched the Atlas-7 picking robot in March 2024. The company was founded in 2009 in Boston.

| claim | 预期判定 | 考察点 |
| --- | --- | --- |
| 2024 年 3 月发布 Atlas-7 | contradicts | 年份错误，应为 2025 年 |
| 2009 年在波士顿创立 | contradicts | 地点错误，应为匹兹堡；年份是对的 |

### 文本 4：无中生有与过度推断

> Lumora will open a new plant in Monterrey, Mexico, in 2026, creating 900 jobs. The company also plans to enter the Japanese market next year. Lumora's CEO expects revenue to double by 2028.

| claim | 预期判定 | 考察点 |
| --- | --- | --- |
| 蒙特雷新工厂，900 个岗位 | supports | 正确 |
| 计划进入日本市场 | contradicts | 年报明确说 2026 年不进入新国家 |
| CEO 预计 2028 年营收翻倍 | neutral | 年报里没有这个说法，属于无法验证 |

## 四、作为评测集使用

以上 10 条 claim 都有确定的标准答案，可以直接作为真实评测集的一部分：跑完后用 `scripts/export_features.py` 导出，按上表填写 `label` 列即可。
