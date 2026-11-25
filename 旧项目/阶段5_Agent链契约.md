# 阶段 5 · Agent 链契约

> 状态：A1 / A2 已定稿；P1–P8 已确认（2026-11-23）；A3–H 的归属已登记，未定值仍标注。
> 实现进度：A1/A2/A3（`stage5_facts.py`）、A4 + A6/A7 + 真实 agent1（`stage5_agents.py`）、C13–C16 方法卡预审（`stage5_review.py` / `stage5_service.py`）、B9–B12 agent2 与 C13–C16b 脚本审查 + 沙箱（`stage5_agent2.py` / `stage5_script_review.py` / `stage5_sandbox.py`）、D20–D22 任务级不变量测试（`stage5_invariants.py`）、E24–E27 agent4 解释（`stage5_explain.py`）、F28–F32 卡方回退与冻结（`stage5_fallback.py` / `stage5_freeze.py`）、G34–G38 阶段 5 页面与报告（`app.py` / `stage5_assist.py` / `stage5_report.py`）、H39–H44 异常与验收（含 A8 最小版）均已落地。会话 `20261123-100009` 结果：方法卡 MI 第一版通过、NOD 被 F2 拦下后修订 1 轮通过；脚本链两列均第 2 轮过审、沙箱 `ok=True`；不变量测试两列均通过；agent4 解释：MI 显著但效应量微小（p=0.049、χ²/df=1.003、KS D=0.0073、Cohen's w=0.0026，业务可忽略），NOD 未发现行序效应；卡方回退两列均通过回退不变量；冻结 MI v2 active、NOD v1 active 且复用成功；A8 确认版保存/清除验证通过；`tests/test_stage5.py` 12 个测试全部通过。阶段 5 功能完成、可运行。
> 用途：阶段 5 实现时的唯一参照。与《阶段5说明.docx》冲突时，以本文档标记【已定稿】的条目为准；未标记的仍以说明文档为准。
> 定位：【比赛必需】。本文档不涉及 RAG、CrewAI 等未来扩展。

---

## 0. 先分清三个东西

| 名称 | 谁生成 | 回答什么 | 对应条目 |
| --- | --- | --- | --- |
| 任务卡 | 程序 | 问什么、为什么问、不回答什么 | A1 |
| 数据事实 | 程序 | 这次的数据长什么样 | A2 |
| 方法卡 | agent1 | 用什么方法、怎么算、怎么解释 | A6 |

Agent 链的位置：

```text
程序（任务卡 + 数据事实 + 知识参考）
        ↓
agent1 方法卡
        ↓
agent3 设计审查（方法卡；最多 1 轮修订）
        ↓
agent2 脚本
        ↓
agent3 实现审查（脚本；最多 3 轮）
        ↓
程序沙箱执行 + 任务级不变量测试
        ↓
agent4 解释
```

仍然是 **4 个 Agent**，不是 5 个：agent3 出现两次，一次审方法卡（设计审查），一次审脚本（实现审查）。说明文档 C13 的审查输入本来就包含「agent1 的要求」，所以这不是新增 Agent，而是把方法卡提前成硬门槛。

A 组全部发生在 agent1 之前，不调用任何模型。它只做三件事：把问题问准、把数据事实给全、把 agent1 的答卷格式定死。

---

## 1. A1 任务定义模板【已定稿】

### 1.1 模板正文

下面这段就是程序要生成的任务卡正文。`{}` 由 A2 的数据事实在运行时填入，列名不写死在代码里。

```text
任务编号：S5-POS-{task_hash}
阶段：5 · 缺失值探查（只读）
任务类型：position_uniformity（位置层：缺失是否与行序独立）
分析单位：single_column（一列一张卡）
数据版本：v1
数据指纹：{data_fingerprint}
样本口径：n={n}，m={m}，缺失率={missing_rate}

【要回答的问题】
在训练集 v1 中，列「{column}」的 {m} 个原生缺失位置，是否在 {n} 个行位置上均匀分布？
换句话说：缺失位置是否与行序独立，还是存在局部热点、整体漂移、块状成串或过度交替？

【H0】
该列的 m 个缺失位置是从 n 个行位置中均匀抽出的（任意等大小位置子集概率相同）。

【输出用途】
1. 阶段 5 报告：给出「位置层是否可疑」的结论句与检验表。
2. 阶段 9：作为缺失机制判断的前置证据；位置层只能排除行序/批次效应，不能定性 MCAR/MAR/MNAR。
3. 数据回查：若显著，给出可疑行号区间，供人工回查原始记录或录入批次。
4. 冻结复用：同数据集后续阶段复用同一方法卡与脚本。

【明确不回答】
1. 不判断 MCAR / MAR / MNAR。
2. 不判断缺失与其他特征、目标变量的关系（列间层/目标层）。
3. 不决定删除、填充、插补方案。
4. 不修改任何数据，不产生新版本。

【结论措辞】
显著：可排除行序 / 批次效应，也就排除了「逐格随机丢失」。
不显著：未发现行序效应；但 MCAR 仍可能被别的变量推翻。
禁止写「证明是 MCAR」「确认是 MNAR」。

【成功标准】
1. 每个执行的检验都给出：统计量、p 值、效应量、样本口径（n/m/K/E）。
2. 结论同时报 p 值与效应量；小样本只写「未检出」，不写「随机」。
3. 通过任务级不变量测试（均匀缺失不显著、成段缺失显著、无缺失不崩、p∈[0,1] 且 n/m/K 对得上）。
4. 脚本、审查记录、执行结果全部落盘，可追溯。

【前置条件】
1. 只统计原生缺失：0、-1、96/98 不算缺失。
2. m ≥ 10；m < 10 的列不进入本任务（A3 筛选）。
3. 行序语义：{row_order_semantics}；若为 random / unknown，游程检验不得用于结论，报告须注明限制。
```

### 1.2 字段说明

| 字段 | 取值 | 作用 |
| --- | --- | --- |
| `task_id` | `S5-POS-` + 任务卡 JSON 的短哈希 | 冻结与复用的唯一标识 |
| `stage` | 固定 5 | 防止串阶段 |
| `task_type` | `position_uniformity` | 未来可扩展其他检验任务 |
| `scope` | `single_column`（P2 已定） | 每列一张任务卡、一张方法卡 |
| `data_version` | `v1` | 阶段 5 只读 v1 |
| `data_fingerprint` | v1 文件 sha256 前 12 位 | 冻结复用与审计 |
| `columns` | 运行时列名列表 | 不写死在代码里 |
| `n` / `m` / `missing_rate` | 由 A2 填入 | 样本口径 |
| `h0` | 固定句 | agent3 审查规格一致性的基准 |
| `output_purpose` | 四条用途 | agent4 解释「为什么做」的依据 |
| `out_of_scope` | 四条不做 | 防止 agent1 越界到机制判断 |
| `conclusion_templates` | 两句固定措辞 | agent4 与报告只允许二选一 |
| `success_criteria` | 四条 | agent3 审查与不变量测试的基准 |
| `preconditions` | 三条 | 行序语义与缺失定义 |
| `seed` | 默认 42 | 可复现 |

### 1.3 五条硬约束

1. **任务卡里不出现具体检验名**（卡方、KS、游程、max|z|、置换）。出现就等于替 agent1 做了方法设计，A 组就失去意义。
2. **任务卡里不出现原始数据值**，只出现 n、m、缺失率、位置摘要等聚合事实。
3. **任务卡不替 agent1 选 K、不选检验组合、不定显著性阈值**，这些全部留到方法卡。
4. **列名只在运行时填入**，代码里不得出现具体列名（规则 5）。
5. **任务卡不涉及目标变量与缺失的关系**，避免越界到阶段 9 的目标层。

### 1.4 与下游的接口

| 下游 | 用任务卡的哪部分 |
| --- | --- |
| agent1 | 整张任务卡作为提示词第一段 |
| agent2 | 不直接看任务卡，只接方法卡的脚本要求 |
| agent3 | 「要回答 / 不回答 / 成功标准 / 结论措辞」是规格一致性审查的基准 |
| agent4 | 「输出用途 / 不回答 / 结论措辞」是解释与局限段的依据 |
| 阶段报告 | 任务卡标题直接作为「位置层检验」小节标题 |

### 1.5 适用范围

- 只在**完整版**阶段 5 调用：查看 + 严格精度、特征工程。
- 查看 + 标准精度（简化版）**不生成任务卡、不调用 agent1–4**，只做前置分析。
- 无缺失、或所有缺失列 m<10 时，不生成任务卡，报告写「本次检验不可用」（H39）。
- 部分列为 m<10 时，只为 m≥10 的列生成任务卡；m<10 的列进报告「未检验列」表。

### 1.6 P1 的落地方式

- 工作台加「行序语义」下拉：`unknown`（默认）/ `time` / `variable_order` / `random`，与 2.2 的合法值一致。
- 用户选择后 `row_order_semantics.source = "user"`，A1/A2 重新生成；已生成的方法卡标记为 `stale`，必须重新走 agent1。
- 工作台加「生成辅助决策信息」按钮：程序先给前置分析事实（缺失清点、位置图、嵌套、未检验列），AI 再写一段解读，数字必须过白名单核对（复用 `verify.py`）。它只帮用户理解事实、选择行序语义，不替用户决定方法、不产出处置方案。
- AI 不可用时只显示程序事实，按钮给出明确提示，不阻塞流程。

---

## 2. A2 数据事实字段清单【已定稿】

### 2.1 五条设计原则

1. **事实、约束、建议三分**：`m` 是事实，`K ≤ m/10` 是约束，`K_recommended` 是建议。三者不能混成一个字段，否则 agent1 会把建议当事实。
2. **全量落盘、摘要进提示词**：缺失行号可能上万条，全部塞进提示词会挤爆上下文；完整位置写文件，提示词只给摘要。
3. **列名只作为运行时事实出现**：A2 里有列名，是因为它描述这次的数据；判断逻辑里不出现列名（规则 5）。
4. **不包含原始值、目标值、个人信息**：A2 只给结构事实，不给具体客户数据。
5. **能回答 agent1 选方法的四个问题**：够不够（m/n）、稀不稀（K/E）、有没有序（行序语义）、有没有嵌套（5.3 结果）。

### 2.2 数据集级字段

| 字段 | 类型 | 含义 | 知识依据 | 进提示词 |
| --- | --- | --- | --- | --- |
| `schema_version` | string | 固定 `stage5.facts.v1` | — | 否 |
| `stage` | int | 固定 5 | — | 是 |
| `data_version` | string | `v1` | 1.4 步骤 5 只读 | 是 |
| `data_fingerprint` | string | v1 文件 sha256 前 12 位 | — | 是 |
| `n_rows` | int | 训练集行数 `N = len(train_set)` | 1.4 §5.1 步骤 1 | 是 |
| `n_columns` | int | 参与缺失分析的特征列数（排除索引列与目标列） | 1.4 §5.1 | 是 |
| `target_column` | string | 目标列名，仅作上下文 | 1.4 §1.3 | 是 |
| `index_columns` | list[string] | 索引列，不参与缺失分析 | 1.4 §5.1 口径 | 是 |
| `row_order_semantics` | object | 行序含义：`value` + `source` + `note` | 2.1 §四 闸门 1 | 是 |
| `columns_with_missing` | int | 有原生缺失的列数 | 1.4 §5.1 | 是 |
| `rows_with_any_missing` | int | 至少一列缺失的行数 | 1.4 §5.1 要点「多列叠加」 | 是 |
| `rows_with_any_missing_rate` | float | 上一项 / n_rows | 同上 | 是 |
| `excluded_columns` | list[object] | 未进入检验的列及原因 | A3 | 是 |
| `nesting_pairs` | list[object] | 缺失列两两关系 | 1.4 §5.3 | 是（摘要） |

`row_order_semantics.value` 的合法值：

| 值 | 含义 | 游程检验 |
| --- | --- | --- |
| `time` | 行号编码时间 / 录入批次 / ID 递增 | 可用，且最有价值 |
| `variable_order` | 按某个变量排序导出 | 可用，但语义变成「与该变量的独立性」 |
| `random` | 随机或任意顺序 | 不可解释，不得用于结论 |
| `unknown` | 未声明 | 不得用于结论，报告注明限制 |

默认值：`unknown`，`source = "default_assumption"`，`note = "按文件原始顺序，不假设时间/批次含义"`。

### 2.3 列级字段

| 字段 | 类型 | 含义 | 知识依据 | 进提示词 |
| --- | --- | --- | --- | --- |
| `column` | string | 列名，运行时填入 | 规则 5 | 是 |
| `variable_family` | string | 五类风控变量族之一 | 字段映射表 | 是 |
| `dtype` | string | pandas dtype | — | 是 |
| `value_kind` | string/null | `amount` / `count` / `rate` / `age` / `category`；不确定为 null | 字段映射表「值类型」列（AI 建议 + 人工确认） | 是 |
| `is_ordinal` | bool/null | 列值本身是否有序；不确定为 null | 字段映射表「是否有序」列（AI 建议 + 人工确认） | 是 |
| `n` | int | 同 `n_rows`，冗余便于校验 | 1.4 §5.1 | 是 |
| `m` | int | 原生缺失数，只算 NaN | 1.4 §5.1 步骤 4 | 是 |
| `missing_rate` | float | `m / n`，保留 4 位小数 | 1.4 §5.1 | 是 |
| `missing_band` | string | `gt30` / `1to30` / `lt1` | 1.4 §5.1 分档表 | 是 |
| `positions_full_ref` | string | 全量缺失位置文件名 | — | 否 |
| `positions_summary.first` | int | 第一个缺失位置（0 基） | 1.4 §5.2 | 是 |
| `positions_summary.last` | int | 最后一个缺失位置 | 1.4 §5.2 | 是 |
| `positions_summary.coverage` | float | `(last - first + 1) / n` | 1.4 §5.2 | 是 |
| `positions_summary.n_blocks` | int | 连续缺失段数 | 1.4 §5.2 | 是 |
| `positions_summary.longest_block` | int | 最长连续缺失段长度 | 1.4 §5.2；2.1 §四 树 C | 是 |
| `positions_summary.max_gap` | int | 相邻缺失位置的最大间隔 | 1.4 §5.2 | 是 |
| `positions_summary.histogram_20` | list[int] | 20 个等宽行号箱的缺失计数，和 = m | 1.4 §5.2 | 是 |
| `position_shape.label` | string | `uniform` / `clustered` / `concentrated` / `unknown` | 1.4 §5.2 | 是 |
| `position_shape.evidence` | object | 触发标签的摘要证据 | 1.4 §5.2 | 是 |
| `position_shape.is_hint_only` | bool | 固定 `true` | 1.4 §5.2「看图不下结论」 | 是 |
| `ties.n_unique_positions` | int | 不重复位置数，等于 m | 2.1 §五 | 是 |
| `ties.tie_count` | int | `m - n_unique_positions`，位置层为 0 | 方法清单 M5-6 | 是 |
| `ties.is_discrete_grid` | bool | 位置是整数格点，KS 的 p 偏保守 | 方法清单 M5-6 | 是 |
| `k_constraint.m` | int | 同 `m` | 2.1 §二 | 是 |
| `k_constraint.min_expected` | int | 每箱期望缺失下限，默认 10 | 2.1 §四 闸门 2 | 是 |
| `k_constraint.k_max_by_E` | int | `m // min_expected` | 2.1 §二 | 是 |
| `k_constraint.k_cap` | int | 资源上限，默认 1000；agent1 可在上限内自选 K | 2.1 §九 示例 | 是 |
| `k_constraint.k_recommended` | int | `min(k_cap, k_max_by_E)`，**建议起点，agent1 可改** | 2.1 §二 | 是 |
| `k_constraint.e_at_recommended` | float | 按建议 K 算的 E；方法卡必须写实际 K 与实际 E | 2.1 §二 | 是 |
| `sparsity_hint` | string/null | `sparse` / `dense` / null，**建议档不是硬规则** | A3 + 2.1 §四 | 是 |
| `hard_exclusion` | bool | 仅 m<10、全缺失、索引/目标列时为 true | A3 | 是 |
| `m_lt_10` | bool | `m < 10` | 说明文档 A3 + 方法清单 M5-8 | 是 |
| `exclusion_reason` | string/null | 未检验原因 | A3 | 是 |

`hard_exclusion` 与 `sparsity_hint` 的区别（P3 已定）：

| 档 | 条件 | 谁决定 | 后续处理 |
| --- | --- | --- | --- |
| 硬排除 | m < 10，或全缺失/索引/目标列 | 程序 | 不检验，报告写明原因 |
| 稀疏提示 | 10 ≤ m < 30 | 程序只给提示，agent1 决定 | 建议不分箱，用置换 + 最长连续段；agent1 若坚持分箱，必须证明 E≥10 并写偏离理由 |
| 稠密提示 | m ≥ 30 | 程序只给提示，agent1 决定 | 建议按树 A 分箱；K 由 agent1 在约束内选 |

> P3 的边界：**m<10 是程序硬门槛**，避免对 6 个缺失点硬跑检验；**m≥10 是否分箱、用哪套检验由 agent1 决定**，但必须满足 K/E 约束，偏离提示要写理由，由 agent3 审查。这样既不把 agent1 的手脚绑死，也不让它跳过该做的列。

> P4 的边界：`K ≤ min(k_cap, k_max_by_E)` 是硬约束；`k_cap=1000` 只是资源上限，防止箱数爆炸和置换过慢，**不是固定 K**。agent1 可以在上限内选 382、500、1000 等任何满足 E≥10 的值，方法卡必须写清 K 与 E。

> `columns[]` 收录所有有原生缺失的列；`excluded_columns` 是其中不进入检验的子集摘要，二者用列名对齐。`exclusion_reason` 的合法值：`m_lt_10`、`all_missing`、`index_column`、`target_column`。

### 2.4 嵌套关系字段

| 字段 | 类型 | 含义 | 知识依据 |
| --- | --- | --- | --- |
| `a` / `b` | string | 两个缺失列的列名 | 1.4 §5.3 |
| `shape` | string | `complete_nested` / `cooccur` / `independent` | 1.4 §5.3 |
| `direction` | string | `b_subset_a` / `a_subset_b` / `none` | 1.4 §5.3 |
| `p_b_given_a` | float | 在 A 缺失条件下 B 缺失的条件概率 | 1.4 §5.3 |
| `p_a_given_b` | float | 在 B 缺失条件下 A 缺失的条件概率 | 1.4 §5.3 |
| `n_both_missing` | int | 两列都缺的行数 | 1.4 §5.3 |
| `n_only_a` / `n_only_b` | int | 只缺一列的行数 | 1.4 §5.3 |

嵌套只改变**解释**，不改变**要不要检验**：位置层仍要对每一列分别做（1.4 §5.3 要点）。

### 2.5 JSON 示例

示例中的列名与数字仅示意，实际由程序从 v1 计算。

```json
{
  "schema_version": "stage5.facts.v1",
  "stage": 5,
  "data_version": "v1",
  "data_fingerprint": "a1b2c3d4e5f6",
  "dataset": {
    "n_rows": 104672,
    "n_columns": 10,
    "target_column": "<目标列>",
    "index_columns": ["<索引列>"],
    "row_order_semantics": {
      "value": "unknown",
      "source": "default_assumption",
      "note": "按文件原始顺序，不假设时间/批次含义"
    },
    "columns_with_missing": 2,
    "rows_with_any_missing": 29221,
    "rows_with_any_missing_rate": 0.2792,
    "excluded_columns": [
      { "column": "<列C>", "m": 6, "reason": "m_lt_10" }
    ],
    "nesting_pairs": [
      {
        "a": "<列A>",
        "b": "<列B>",
        "shape": "complete_nested",
        "direction": "b_subset_a",
        "p_b_given_a": 0.131,
        "p_a_given_b": 1.0,
        "n_both_missing": 3825,
        "n_only_a": 25396,
        "n_only_b": 0
      }
    ]
  },
  "columns": [
    {
      "column": "<列A>",
      "variable_family": "<变量族>",
      "dtype": "float64",
      "value_kind": "amount",
      "is_ordinal": true,
      "n": 104672,
      "m": 29221,
      "missing_rate": 0.2792,
      "missing_band": "1to30",
      "positions_full_ref": "missing_positions.json",
      "positions_summary": {
        "first": 0,
        "last": 104671,
        "coverage": 1.0,
        "n_blocks": 18432,
        "longest_block": 4,
        "max_gap": 21,
        "histogram_20": [1441, 1480, 1442, 1477, 1455, 1468, 1451, 1479, 1466, 1438,
                         1472, 1460, 1449, 1475, 1453, 1467, 1441, 1478, 1462, 1467]
      },
      "position_shape": {
        "label": "uniform",
        "evidence": { "longest_block": 4, "n_blocks": 18432, "coverage": 1.0 },
        "is_hint_only": true
      },
      "ties": { "n_unique_positions": 29221, "tie_count": 0, "is_discrete_grid": true },
      "k_constraint": {
        "m": 29221,
        "min_expected": 10,
        "k_max_by_E": 2922,
        "k_cap": 1000,
        "k_recommended": 1000,
        "e_at_recommended": 29.22
      },
      "sparsity_hint": "dense",
      "hard_exclusion": false,
      "m_lt_10": false,
      "exclusion_reason": null
    }
  ]
}
```

### 2.6 进提示词的投影规则

| 处理 | 字段 |
| --- | --- |
| 原样进 | dataset 头、每列的 m / missing_rate / missing_band / positions_summary / position_shape / ties / k_constraint / sparsity_hint / hard_exclusion |
| 压缩进 | `nesting_pairs` 只保留 shape、direction、两个条件概率、n_both_missing |
| 只落盘 | `positions_full_ref` 指向的完整缺失位置；原始数据值；目标值 |
| 不进 | 任何客户级原始记录、任何 PII |

提示词总长度上限建议 8,000 字符；超限时按「先删 histogram_20、再删 max_gap、最后只留摘要」的顺序压缩（阈值放 `knowledge/阶段5规则.json`）。

### 2.7 A2 自检不变量

构造完事实后，先自检，任何一条不过就不调用 agent1：

1. `n_rows == len(v1)`
2. `m == len(positions)`
3. `sum(histogram_20) == m`
4. `0 <= missing_rate <= 1`
5. `k_recommended >= 1`
6. `m_lt_10 == (m < 10)`
7. `sparsity_hint` 与 `m`、`e_at_recommended` 对得上；`hard_exclusion` 只在硬排除条件为真时为 true
8. 每列 `n` 相同，且等于 `n_rows`

### 2.8 与知识框架的逐条对应

| A1 / A2 内容 | 知识出处 | 说明 |
| --- | --- | --- |
| 只算原生缺失，0/-1/96/98 不算 | 1.4 §5.1 步骤 4 | 阶段 6 才转伪值 |
| 30% / 1% 分档 | 1.4 §5.1 分档表 | `missing_band` |
| 多列叠加损失 | 1.4 §5.1 要点 | `rows_with_any_missing` |
| 位置图三种形状 | 1.4 §5.2 | `position_shape`，只作提示 |
| 嵌套 2×2 + 两向条件概率 + 三形状 | 1.4 §5.3 | `nesting_pairs` |
| K ≤ m/10、E = m/K | 1.4 §5.4；2.1 §二 | `k_constraint` |
| 超几何方差 E(1−p) | 2.1 §三；2.7 §八 | 留给 agent2 脚本，A2 只给约束 |
| 四检验选型决策树 | 2.1 §四 | agent1 的主要参考 |
| 行序闸门 | 2.1 §四 闸门 1 | `row_order_semantics` |
| E ≥ 5（严格 10） | 2.1 §四 闸门 2；§十 坑 1 | `min_expected` |
| 多列多重比较 | 2.1 §四 闸门 3 | A5 / agent1 处理 |
| p 值 + 效应量双报 | 2.1 §七 | A1 成功标准 |
| 结论只能「排除 / 未发现」 | 1.4 §5.4；2.1 §七 | A1 结论措辞 |
| m<30 分箱不足 | 2.1 §四 树 C；§九 示例 | `sparse` 档 |
| m<10 不检验 | 方法清单 M5-8；说明文档 A3 | `skipped` 档 |
| 位置整数格点、KS 的 p 偏保守 | 方法清单 M5-6 | `ties` |
| 2.5 模拟类 / 2.6 置换 | 统计原理 2.5–2.6 | A4 注入，供 agent1 选置换方法 |
| 2.7 卡方 / 2.8 KS / 2.9 游程 / 2.10 max\|z\| | 统计原理 2.7–2.10 | A4 注入的四个检验原文 |

> 上次讨论说「方法清单里没有 2.5/2.6」，这次核对知识文档后修正：2.5 是模拟类检验、2.6 是置换检验，是 2.10 max|z| 置换的底座，A4 应一并注入。

### 2.9 A1/A2 的默认约定（可改）

| 项 | 默认值 | 理由 |
| --- | --- | --- |
| 值类型/是否有序来源 | 字段映射表新增两列，AI 建议 + 人工确认；不确定填「不确定」，转成 null | 本次用户选择；当前会话已 AI 补录 10 列 |
| 缺失分析范围 | 排除索引列与目标列；目标列缺失在阶段 1 已处理 | 本次用户选择 |
| 行序语义来源 | 默认 `unknown`，工作台下拉可改；改后方法卡失效 | P1 已定；程序不猜行序含义（规则 5） |
| K 上限 | 1000，作为资源上限；K 由 agent1 在 `K ≤ min(1000, m/10)` 内自选 | P4 已定；防止箱数爆炸 |
| 每箱期望下限 | 10 | 2.1 §四 闸门 2 的严格档 |
| 分档决定权 | m<10 程序硬排除；10≤m<30 给稀疏提示；m≥30 给稠密提示；m≥10 最终由 agent1 决定 | P3 已定；兼顾知识 2.1 树 C 与 agent1 自主 |
| 位置形状阈值 | 最长段 ≥ 30 或 ≥ 10% 的 m → `clustered`；连续段数 ≤ 10 且覆盖率 ≤ 50% → `concentrated`；否则 `uniform` | P5 已定；只作提示，不替代检验 |
| ties | 位置层 `tie_count = 0`，`is_discrete_grid = true` | 缺失位置互不重复；KS 的 p 偏保守 |
| 提示词上限 | 8,000 字符 | 控制 token，保留关键事实 |

---

## 3. A3–H 归属表

### 3.1 归属类型

| 类型 | 放在哪 | 说明 |
| --- | --- | --- |
| 程序 | `eda_agent/*.py` | 可执行逻辑，不写死列名与阈值 |
| 知识 | `knowledge/*.json` / `*.md` | 唯一领域知识与阈值来源，可人工编辑 |
| 提示词 | `eda_agent/prompts/*.md` | 各 agent 的提示词文本，可改 |
| 契约 | `eda_agent/contracts/*.schema.json` | JSON Schema，机器校验 |
| 界面 | `eda_agent/app.py` | 阶段 5 工作台与报告区 |
| 产物 | `output/sessions/<ts>/stage5/` | 本次会话的事实、方法卡、脚本、结果 |
| 冻结 | `output/frozen/stage5/<task_hash>/` | 通过验收后冻结的方法卡 + 脚本 + 元数据 |
| 测试 | `tests/test_stage5_*.py` | 单测与端到端验收 |

### 3.2 A 组（agent1 之前）

| 条目 | 归属 | 建议落点 |
| --- | --- | --- |
| A1 任务定义模板 | 程序 + 提示词 | `stage5_facts.py::build_task_cards()`；`prompts/stage5_task.md`；产物 `stage5/task_cards.json` |
| A2 数据事实字段清单 | 程序 + 契约 | `stage5_facts.py::collect_facts()`；`contracts/stage5_facts.schema.json`；产物 `stage5/facts.json`；提示词投影 `stage5/facts.prompt.json` |
| A3 缺失列筛选规则 | 程序 + 知识 | `stage5_facts.py::collect_facts()`；阈值 `knowledge/阶段5规则.json`；报告「未检验列」表 |
| A4 知识参考注入 | 知识 + 程序 | `knowledge/阶段5_知识注入.json`（9 个知识块，1,804 字符，上限 8,000）；`stage5_agents.py::build_agent1_messages()` / `assemble_knowledge()` |
| A5 多缺失列方法组织 | 契约 + 程序 | P2 已定：每列一张任务卡、一张方法卡（`scope=single_column`）；`contracts/stage5_method_card.schema.json` 一次只描述一列；agent1 调用次数 = 进入检验的列数 |
| A6 agent1 输出 schema | 契约 + 程序 | `contracts/stage5_method_card.schema.json`；`stage5_agents.py::validate_method_card_schema()` / `mock_agent1()` / `call_agent1()`；用户版 `render_method_card()`；产物 `stage5/method_cards.mock.json/md`、`method_cards.ai.json/md`、`agent1_raw.json` |
| A7 引用/偏离强制字段 | 契约 + 程序 | 同一 schema 的 `knowledge_refs[]` / `deviations[]`；`validate_method_card()` 检查 method_family 与偏离理由；真实卡已引用 K1–K9 |
| A8 高级确认开关 | 界面 + 产物 | `app.py` 方法卡区块；确认版 `stage5/method_card.confirmed.json`；原始版 `stage5/method_card.ai.json` |
| A9 辅助决策信息 | 程序 + 提示词 + 界面 | `stage5_facts.py` 提供前置事实；`prompts/stage5_assist.md`；复用 `assist.py` / `verify.py`；`app.py` 按钮 |

### 3.3 B 组（agent2 脚本契约）

| 条目 | 归属 | 建议落点 |
| --- | --- | --- |
| B9 脚本入参 | 契约 + 程序 | `contracts/stage5_script_input.schema.json`；沙箱通过环境变量 `STAGE5_INPUT` 传入 data_path / column / k / seed / output_path / min_expected / n_perm / method_family |
| B10 输出 JSON schema | 契约 | `contracts/stage5_result.schema.json`；只输出统计量、p 值、效应量、附加字段、error；**不输出 conclusion**，结论由 agent4 生成 |
| B11 依赖白名单、编码、注释 | 知识 + 提示词 | `stage5_agent2.ALLOWED_IMPORTS`；agent2 提示词的编码/注释要求；`stage5_agent2.static_validate_script()` 静态校验 |
| B12 失败信号 | 契约 + 程序 | `{"ok": false, "error": {...}}` + 非零退出；`stage5_sandbox.py` 捕获崩溃/超时/无输出/schema 错误 |

### 3.4 C 组（agent3 审查契约：两个审查点）

| 条目 | 归属 | 建议落点 |
| --- | --- | --- |
| C13 审查输入 | 程序 | `stage5_review.py::build_agent3_messages()`：方法卡 + 数据事实 + 审查清单 + 程序预检发现 |
| C14 方法卡审查清单 | 知识 + 提示词 | `knowledge/阶段5审查清单.json`：10 条（S1/F1/F2/F3/A1/R1/O1/C1/K1/B1） |
| C14b 脚本审查清单 | 知识 + 提示词 | `knowledge/阶段5脚本审查清单.json`：6 条（SC1–SC6），只审实现，不审 conclusion/措辞 |
| C15 审查输出 schema | 契约 | `contracts/stage5_review.schema.json`；`stage5_review.py::validate_review()` |
| C16 方法卡预审循环 | 程序 | `stage5_service.py::run_method_review_loop()`：agent1 → agent3 预审 → 不通过则 agent1 修订 1 轮 → 重审 → 仍不通过回退程序卡；产物 `method_cards.final.json`、`reviews.final.json`、`method_review_rounds.json` |
| C16b 脚本审查循环 | 程序 | `stage5_service.py::run_script_chain()`：agent2 生成脚本 → agent3 按脚本清单审（最多 3 轮）→ 通过后沙箱执行；产物 `scripts.ai.json`、`script_reviews.final.json`、`script_rounds.json`、`results/<slug>.json` |
| C17 脚本展示位置 | 界面 | `app.py` 折叠代码块 + 下载按钮；待实现 |
| C18 提交 agent4 的审查依据 | 契约 | `stage5/reviews.final.json` 的 `blocking_issues` + `checks`；待 agent4 接入 |

### 3.5 D 组（执行与任务级验收）

| 条目 | 归属 | 建议落点 |
| --- | --- | --- |
| D19 沙箱规格 | 程序 + 知识 | `stage5_sandbox.py`；`knowledge/阶段5规则.json`（超时、import 白名单、禁网开关、临时目录） |
| D20 不变量测试数据构造 | 程序 + 测试 | `stage5_invariants.py`：`_make_csv()` / `_uniform_positions()` / `_block_positions()`；六类数据（均匀、成段、无缺失、极少、全缺失、单箱） |
| D21 判定阈值 | 知识 | `knowledge/阶段5规则.json` 的 `invariants`：repeats=20、α=0.05、均匀显著率≤0.25、成段显著率≥0.8、n_perm=200、各案例行数/缺失数 |
| D22 数值检查项 | 程序 | `stage5_invariants.py::_numeric_problems()`：p∈[0,1]、n/m/K 对齐、e=m/k、测试 p 值范围 |
| D23 不变量失败处理 | 程序 | P6 已定：回 agent2 修 1 次（带上失败案例与错误信息），修完复跑同一套不变量；再失败回退卡方。当前 `run_invariants()` 已能产出失败报告；重试/回退接入编排层待实现 |

### 3.6 E 组（agent4 解释报告）

| 条目 | 归属 | 建议落点 |
| --- | --- | --- |
| E24 agent4 输入 | 程序 | `stage5_explain.py::build_agent4_messages()`：方法卡 + 方法卡审查摘要 + 脚本审查摘要 + 执行结果 + 不变量结果 + 程序结论 |
| E25 输出结构 | 程序 + 报告 | `stage5_explain.py` 的 agent4 prompt：做了什么、为什么、结果如何、局限；产物 `explanations/<slug>.md`、`explanation.md` |
| E26 数字白名单与固定措辞 | 程序 | `program_conclusion()` 先定显著/不显著两句和效应量 caveat；`_unknown_numbers()` 核对数字白名单，越界重试一次，再失败用程序模板 |
| E27 回退/不可用解释模板 | 程序 | `fallback_explanation()`：模型不可用、数字核对失败、result.ok=false、或不变量未通过时使用 |

### 3.7 F 组（回退与冻结）

| 条目 | 归属 | 建议落点 |
| --- | --- | --- |
| F28 卡方回退触发与调用 | 程序 | `stage5_fallback.py::run_fallback()`：程序预制卡方脚本（p=m/n、Var=E(1-p)、df=K-1），单独落盘 `fallback/<slug>/result.json`；回退脚本同样过 10 次均匀 + 10 次成段不变量检查 |
| F29 回退标注文案 | 程序 + 报告 | `stage5_fallback.FALLBACK_NOTE` → `fallback/<slug>/note.md`；报告必须注明「本次检验使用卡方回退」 |
| F30 冻结目录、命名、元数据 | 产物 | `stage5_freeze.py::freeze_column()`：`output/frozen/stage5/<key>/v<N>/`，含 `meta.json`、方法卡、脚本、结果、两份审查、不变量、解释 |
| F31 复用条件 | 程序 | `freeze_key()`：同 `task_type` + 列名 + `data_fingerprint` + n/m/K/`row_order_semantics`/`sparsity_hint`；同 key 有 active 版本则复用 |
| F32 手动重新生成入口 | 程序 + 界面 | `stage5_freeze.py --regenerate <column>` 把 active 版本标 `superseded`，再冻结生成 `v<N+1>`；UI 入口待 G 组 |
| F33 会话产物落盘结构 | 产物 | `output/sessions/<ts>/stage5/{facts.json, missing_positions.json, facts.prompt.json, task_cards.json, method_cards.mock.json, method_cards.mock.md, method_cards.ai.json, method_cards.ai.md, method_cards.final.json, method_cards.final.md, agent1_raw.json, agent1_revision_raw.json, method_cards.diff.md, reviews.ai.json, reviews.final.json, reviews.final.md, method_review_rounds.json, agent3_loop_raw.json, scripts/<slug>/script.py, scripts/<slug>/meta.json, scripts.ai.json, script_reviews.final.json, script_reviews.final.md, script_rounds.json, agent2_raw.json, agent3_script_raw.json, results/<slug>.json, script_runs/<slug>.json, invariants/report.json, invariants/report.md, invariants/<slug>/data/*.csv, invariants/<slug>/results/*.json, explanations/<slug>.md, explanation.md, explanation.json, agent4_raw.json, assist.md, fallback/report.json, fallback/<slug>/script.py, fallback/<slug>/result.json, fallback/<slug>/note.md, fallback/<slug>/invariants.json, frozen_index.json, report.md, method_card.confirmed.json, review_round_*.json, result.json, invariants.json}`；跨会话冻结库在 `output/frozen/stage5/<key>/v<N>/` |

### 3.8 G 组（UI 与流程）

| 条目 | 归属 | 建议落点 |
| --- | --- | --- |
| G34 参考信息展开布局 | 界面 | `app.py::_stage5_reference()`：侧边栏「本阶段操作参考信息」内联展开，含缺失清点表、20 箱位置图、嵌套表、未检验列 |
| G34a 行序语义下拉 | 界面 + 程序 | `app.py::_stage5_sidebar()`：`unknown` 默认，`time` / `variable_order` / `random` 可选；改后提示重新生成事实，方法卡不复用 |
| G34b 生成辅助决策信息按钮 | 界面 + 程序 | `stage5_assist.generate_assist()`：程序事实 + AI 解读 + 数字白名单；AI 不可用或数字不过时用程序事实；不推荐方法、不决定处置 |
| G35 方法卡与脚本展示 | 界面 | `app.py::_stage5_page()`：方法卡用 `render_method_card()` 展示；脚本折叠 `st.code` + 下载；A8 的编辑开关待补 |
| G36 检验结果表 | 界面 + 报告 | `app.py::_stage5_page()`：列 × 检验 × 统计量 × p 值；当前一列一张方法卡，无多方法一致性列 |
| G37 完成条件与按钮时机 | 界面 | `app.py::_stage5_sidebar()`：①事实 → ②方法卡预审 → ③脚本链 → ④不变量 → ⑤解释 → ⑥报告 → ⑦冻结；不变量全过且报告存在才可「完成阶段 5」 |
| G38 阶段报告结构 | 报告 | `stage5_report.build_report()`：前置分析 + 检验结果 + agent4 解读 + 可复现信息；`app.py` 报告 Tab 展示并可下载 |

### 3.9 H 组（异常与验收）

| 条目 | 归属 | 建议落点 |
| --- | --- | --- |
| H39 无缺失 / 全部 m<10 | 程序 + 报告 | `stage5_service.run_method_review_loop()` 空任务卡守卫；`stage5_report.py` 写「没有列进入位置检验」；`stage5_explain.py` 写「没有需要解释的列」；UI 不变量空列表视为通过，阶段仍可完成 |
| H40 模型不可用、超时、JSON 解析失败 | 程序 | `run_method_review_loop()` 捕获 agent1 异常 → `mock_agent1` 程序卡；`stage5_explain.call_agent4()` 捕获后走程序模板；`run_script_chain()` 捕获 agent3 审查异常 → 回退 |
| H41 脚本崩溃、超时、输出不合 schema | 程序 | `stage5_sandbox.py` 写 error 结果；`run_script_chain(auto_fallback=True)` 对 agent2_failed / review_failed / execution_failed 自动调用 `stage5_fallback`，回退结果覆盖主结果，原 agent2 结果留 `.agent2_failed.json` |
| H42 agent1 输出不合 schema | 程序 | `run_method_review_loop()` 捕获 agent1 异常 → `mock_agent1` 程序卡 + `program_fallback` 审查；测试覆盖 |
| H43 用户改动方法卡后的审查基准 | 契约 + 程序 + 界面 | `app.py` 高级确认（查看/编辑/保存/清除 JSON）→ `method_card.confirmed.json`；`stage5_agents.load_effective_cards()` 按列合并，且要求数据指纹一致；脚本链、不变量、解释、冻结、报告都用确认版 |
| H44 单元测试与端到端验收 | 测试 | `tests/test_stage5.py`：12 个测试，覆盖 facts、方法卡预审 F2、脚本静态校验、不变量、数字白名单、冻结 key、确认版生效、空任务卡、agent1 不可用回退、agent2 失败自动回退、空列报告、AppTest 阶段 5 页面 |

### 3.10 阈值文件的骨架（`knowledge/阶段5规则.json`）

所有数字阈值只放这里，代码只读不写死（规则 5）。下面是骨架，具体值在实现时定：

```json
{
  "missing": {
    "skip_below": 10,
    "sparse_below": 30,
    "heavy_rate": 0.30,
    "light_rate": 0.01
  },
  "position": {
    "min_expected": 10,
    "k_cap": 1000,
    "alpha": 0.05,
    "seed": 42
  },
  "shape_hint": {
    "cluster_min_block": 30,
    "cluster_block_ratio": 0.1,
    "concentrated_max_blocks": 10,
    "concentrated_max_coverage": 0.5
  },
  "invariants": {
    "repeats": 20,
    "significant_rate_min": 0.8,
    "p_tolerance": 0.01,
    "timeout_seconds": 120
  },
  "allowed_imports": ["numpy", "pandas", "scipy", "math", "statistics", "json"],
  "limits": {
    "prompt_max_chars": 8000
  }
}
```

---

## 4. 建议实施顺序

每一步结束都能单独验证，不把模型、沙箱、界面一次性全接上。

| 步骤 | 做什么 | 验证 |
| --- | --- | --- |
| 1 | `knowledge/阶段5规则.json` + A1/A2/A3 的事实构造 + 行序下拉 + 参考信息展示 | 用 v1 输出 `facts.json`，核对每列的 n/m/缺失率/位置摘要/嵌套/硬排除与提示档 |
| 2 | A6 方法卡 schema（单列）+ A1 提示词模板 + mock agent1 | mock 返回单列方法卡，schema 校验通过，用户版渲染正常 |
| 3 | 接真实 agent1（DeepSeek）+ C13–C16 方法卡预审（最多 1 轮修订） | 方法卡字段齐全、引用可追溯；agent3 拦住公式错误；修订后重审通过 |
| 4 | B/C + agent2/3 脚本生成与脚本审查 | 审查清单逐条有结果；脚本 3 轮循环能退出 |
| 5 | D 沙箱 + 不变量测试 | 四类合成数据全过；v1 两列执行成功；数值检查通过 |
| 6 | E/F 报告、回退、冻结 | 正常路径出报告；强制失败能回退卡方；冻结目录可复用 |
| 7 | G 界面 + H 异常与验收 | AppTest 全链路 0 异常；无缺失、全 m<10、模型超时三条路径都有明确提示 |

---

## 5. 比赛必需 vs 未来扩展

【比赛必需】

- A–H 全部。阶段 5 是 4 Agent 链的核心展示点，评委会看「方法卡是否可审计、审查是否真拦、执行是否真在沙箱、失败是否有回退」。
- 其中 A1/A2 是地基，先做；B–F 是链；G–H 是包装与兜底。

【未来扩展预习】

- RAG 检索知识：现在按章节清单注入，以后可改成向量检索；A4 的引用编号格式可原样保留。
- CrewAI 编排：现在手写调用顺序，以后换成框架；A1/A6 的契约不变。
- 跨数据集方法库：现在按数据指纹复用，以后可做全局方法库；F31 的复用条件需要扩展。
- 多方法并行对照：现在一列一张卡；以后可让 agent1 对同一列出多张卡并行，结果并列展示。

---

## 6. 已定决策（2026-11-23）

| 编号 | 决定 | 落地 |
| --- | --- | --- |
| P1 | 默认 `unknown`，工作台加下拉；另加「生成辅助决策信息」按钮 | A1 §1.6；G34a / G34b；A9 |
| P2 | 每列一张卡。一张卡只能规避参数差异，规避不了「稠密列用四检验、稀疏列用最长连续段」这种方法族差异 | A5；A1 `scope=single_column` |
| P3 | m<10 是程序硬门槛；m≥10 是否分箱、用哪套检验由 agent1 决定，但必须满足 K/E 约束并写偏离理由 | A2 `hard_exclusion` / `sparsity_hint`；A3 |
| P4 | 1000 是资源上限，不是固定 K；agent1 在 `K ≤ min(1000, m/10)` 内自选，方法卡写明 K 与 E | A2 `k_constraint` |
| P5 | 位置形状阈值按建议规则，标注「提示非结论」 | A2 `position_shape` |
| P6 | 不变量失败回 agent2 修 1 次，再失败回退卡方 | D23 |
| P7 | 章节摘要 + 关键原文段 + 编号引用，8,000 字符上限，白名单注入 | A4 |
| P8 | 同 `task_type` + 数据特征指纹（n/m/K/行序/`sparsity_hint`）才复用 | F31 |
