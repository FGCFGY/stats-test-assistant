# 历史检验记录与 AI 解读（功能契约）

> 功能 id：`history`
> 版本：v0.1
> 状态：v0.1 定稿（2026-12-08；用户确认）
> 适用：现有四张已结卡（均值、相关、单组比例、缺失率与模式）
> 定位：结果回看 + 跨记录参考解读；不改变任何卡的正式结果、证据包与 AI 边界。

---

## 1. 功能定位

### 1.1 这是什么

- 一个全局的**历史检验记录**侧边栏：记录每次已完成的 `verified` 检验；
- 点击一条记录，弹出**只读结果窗口**，可再次查看该次结果与稳健性面板快照；
- 勾选 1–5 条同一数据集的记录，点击「AI 解读检验结果」，进入独立页面；
- AI 解读是**非正式参考**：不写回记录、不进入证据包、不改变任何统计结论。

### 1.2 明确不做

| 不做 | 说明 |
| --- | --- |
| 不记录 `blocked` / `failed` | 只记录 `verified`；失败尝试不进入历史 |
| 不存原始行 / 原始 CSV | 只存结果摘要、事实、样本流、面板快照 |
| 不删除历史 | 只增不删；后续如需要清理，另立功能 |
| 不在历史里重新跑检验 | 历史详情只读；要重跑请回原分析流程 |
| 不重新计算面板 | 历史展示 run 时保存的默认面板快照；不交互 |
| 不把 AI 解读写回结果/证据 | AI 输出只在解读页面展示，不落盘 |
| 不做跨数据集比较 | 选中的记录必须属于同一数据集指纹 |
| 不做用户/权限系统 | 单机本地应用，历史全局可见 |
| 不做时序/面板/多表 | 沿用项目总边界 |

---

## 2. 已定决策

| 决策 | 结果 |
| --- | --- |
| 历史范围 | 持久化，JSON 文件放在 `output/history/` |
| 记录范围 | 只记 `verified` |
| 面板 | run 后存默认面板快照；历史详情只读 |
| AI 解读边界 | **项目级例外**：只有历史解读页允许自由解读；其他 AI 边界不变 |
| AI 选择范围 | 同一数据集，1–5 条；单条允许，只做单条解读 |
| AI 日志 | **不保存**；prompt 与输出只在内存中，响应后丢弃 |
| AI 位置 | 独立页面 `/history/interpret` |
| 记录详情 | 侧边栏点击 → 只读结果弹窗 |
| 存储格式 | JSON 索引 + 每条记录一个 JSON 文件；v1 不上 SQLite |

---

## 3. 数据模型

### 3.1 历史记录（record）

```text
{
  record_id: str,                 # 例：20261208_143012_a1b2c3d4
  created_at: str,                # ISO 时间
  dataset: {
    id: str | null,               # 示例数据 id；上传数据为 null
    label: str,                   # 数据集显示名
    fingerprint: str              # 数据指纹；用于同一数据集校验
  },
  card_id: str,
  card_version: str,
  card_type: "test" | "estimate" | "check",
  intent: "compare" | "relation" | "risk" | "quality",
  title: str,
  question: str,
  status: "verified",
  headline: str,                  # 结果页第一句结论；确定性模板生成
  method: object | null,          # 卡片方法摘要；检查卡为 null
  result: object,                 # 该卡的 result
  blocks: object,                 # 该卡的结果块
  card_extras: object | null,     # 方法对比等卡片扩展
  sample_flow: object,
  panel_snapshot: object | null,  # 默认面板快照；无面板卡为 null
  panel_error: str | null,        # 面板快照生成失败时的原因
  evidence: {
    available: bool,
    files: [str]                  # evidence / report
  },
  source: {
    session_id: str | null,       # 仅排障用；不用于重算
    app_version: str
  }
}
```

### 3.2 索引条目（index item）

索引只存列表需要的轻量字段，不存完整 blocks：

```text
{
  record_id,
  created_at,
  dataset: { id, label, fingerprint },
  card_id,
  card_version,
  card_type,
  intent,
  title,
  status,
  headline,
  has_panel,
  evidence_available
}
```

### 3.3 禁止字段

历史记录中不得出现：

- 原始行、原始单元格值、完整 DataFrame；
- API Key、LLM prompt、LLM 原始响应；
- 用户上传文件的本地绝对路径；
- `config.local.json` 内容；
- 任何 `blocked` / `failed` 的数字结果。

---

## 4. 存储

### 4.1 目录

```text
output/history/
  index.json                    # 索引；按 created_at 倒序
  records/
    <record_id>.json            # 单条记录详情
```

- 只增不删；
- 写入使用临时文件 + 原子替换；
- 索引写失败时，不阻塞主结果返回，但主响应带 `history_saved: false` 与错误信息；
- 记录写失败时，索引不加入该条目；
- 索引损坏时，历史接口返回 500 并可读错误，不静默重建。

### 4.2 记录 id

```text
YYYYMMDD_HHMMSS_<8位随机hex>
```

- 时间前缀保证可排序；
- 随机后缀避免同一秒冲突；
- 全小写，只含数字、字母、下划线。

### 4.3 记录不可变

- 记录写入后不再修改；
- 不提供编辑 / 删除接口；
- 面板快照、证据路径都在写入时固定。

---

## 5. 记录创建

### 5.1 触发时机

- 只在该次 run 返回 `status = verified` 且 `run_status = verified` 时创建；
- `blocked` / `failed` 不创建；
- 记录创建发生在结果返回前；如果历史写失败，主结果仍然返回，附 `history_saved: false`。

### 5.2 面板快照

- 均值卡：使用均值卡面板默认参数生成快照；
- 相关卡：使用相关卡面板默认参数生成快照；
- 单组比例：保存 04 精度曲线 + 05 覆盖模拟的默认结果；
- 缺失率与模式：`panel_snapshot = null`；
- 面板快照生成失败：记录仍创建，`panel_snapshot = null`，`panel_error` 写原因；
- 快照只用于展示，不用于重新计算，不改变正式结果；
- 快照不包含原始行。

### 5.3 标题与 headline

- `title` 来自 CardSpec；
- `headline` 由确定性模板生成，例如：
  - 均值卡：“违约组与非违约组的收入均值差为 X，95% CI …”
  - 相关卡：“收入与逾期天数的 Pearson r = …”
  - 比例卡：“样本比例 …，95% CI …”
  - 缺失卡：“本次检查 N 列，完整行 …”
- 不使用 LLM 生成 headline。

---

## 6. API

### 6.1 列表

```text
GET /api/history?limit=50&offset=0
```

返回：

```text
{
  items: [index item],
  total: int,
  limit: int,
  offset: int
}
```

- 按 `created_at` 倒序；
- 默认 `limit=50`，最大 200；
- 不需要 session_id；历史跨会话。

### 6.2 详情

```text
GET /api/history/{record_id}
```

返回完整 record；不存在返回 404 `HISTORY_NOT_FOUND`。

### 6.3 AI 解读

```text
POST /api/history/interpret
{
  "record_ids": ["...", "..."]
}
```

校验：

- 1–5 条；
- 全部存在且 `status = verified`；
- 全部属于同一 `dataset.fingerprint`；
- 不满足返回 400，错误码：
  - `HISTORY_SELECTION_EMPTY`
  - `HISTORY_SELECTION_TOO_MANY`
  - `HISTORY_NOT_FOUND`
  - `HISTORY_DATASET_MISMATCH`

返回：

```text
{
  records: [index item],
  facts: [ { record_id, fact_id, label, value, display } ],
  interpretation: {
    text: str,
    model: str,
    generated_at: str,
    disclaimer: str
  }
}
```

- 不落盘：prompt、原始响应、解读文本都不写入 `output/history`；
- 不进入证据包；
- 不改变任何历史记录；
- LLM 未配置 / 调用失败：返回 503 `AI_UNAVAILABLE`，页面显示重试，不生成假解读。

---

## 7. 前端

### 7.1 侧边栏抽屉

- 全局可访问，入口放在 TopBar；
- 抽屉从右侧拉出，宽约 380–440px；
- 顶部：标题「历史检验记录」、刷新按钮、关闭按钮；
- 列表项：
  - 卡片类型 / 标题；
  - 数据集标签；
  - headline；
  - 时间；
  - 是否有面板、是否有证据；
- 空状态：「还没有已完成的检验记录」；
- 加载 / 错误状态必须有明确提示；
- 不阻断主页面操作。

### 7.2 记录详情

- 点击列表项 → 只读结果弹窗；
- 弹窗内容按 `card_id` 复用对应结果组件：
  - 主结论 / 结果块；
  - 面板快照（只读）；
  - 证据下载链接（复用现有 evidence 文件）；
- 弹窗顶部显示数据集、时间、卡片版本；
- 不提供「重新计算」「修改方案」；
- 面板快照缺失时显示「该记录未保存面板快照」，不重新请求。

### 7.3 多选与 AI 解读

- 列表项前有 checkbox；
- 选中 1–5 条；
- 不同数据集时：
  - 允许勾选，但「AI 解读检验结果」禁用；
  - 提示「只能选择同一数据集的记录」；
- 超过 5 条：禁用并提示；
- 选中 1 条：按钮文案「AI 解读这条结果」；页面标注「单条解读」；
- 选中多条：按钮文案「AI 解读检验结果」；
- 点击后进入 `/history/interpret`，通过路由 state 传递 `record_ids`；
- 页面刷新后如果丢失选择，提示返回历史重新选择；
- 不做 URL 持久化，不把解读写入历史。

### 7.4 AI 解读页

页面结构：

1. 顶部：返回历史、标题「AI 解读检验结果」；
2. 选中记录卡片：数据集、卡片类型、headline、时间；
3. 后端事实摘要：按记录列出关键事实；
4. AI 自由解读：模型输出；
5. 固定边界声明：
   - “AI 自由解读，非正式结论”；
   - “可能包含模型生成的数字，需人工复核”；
   - “不进入证据包，不改变历史记录”；
6. 不提供“下载为证据”；可复制文本。

---

## 8. AI 解读（项目级例外）

### 8.1 角色

新增受限角色 `history_interpret`，只服务历史解读页。

- 不属于四张卡的 agent1 / agent4 链路；
- 不参与方法选择、统计计算、判定、边界生成；
- 只在 `/api/history/interpret` 中调用；
- 使用现有 LLM 客户端与配置，不新增 API Key。

### 8.2 输入

只允许：

- 选中记录的 index 字段；
- 结果摘要、blocks、card_extras、sample_flow；
- 后端整理的事实表；
- 面板快照的摘要字段（如需要）。

禁止：

- 原始 CSV / 原始行 / 单元格值；
- 未选中的记录；
- 证据文件全文；
- API Key；
- 其他用户数据。

### 8.3 自由解读的边界

本功能是项目级例外：允许模型自由组织语言、比较和总结，**可能包含模型生成的数字**。因此必须满足：

1. 只出现在历史解读页；
2. 不写回历史记录；
3. 不写入 `evidence.json` / `report.md`；
4. 不改变任何 `status` / `run_status`；
5. 页面固定标注“非正式、可能包含模型生成数字、需人工复核”；
6. 不把 AI 文本当作统计判定；
7. 不保存 prompt / 输出日志；响应后丢弃；
8. 不新增数据集、不跨数据集比较；
9. 不生成新的检验、p 值、CI 或因果结论作为“正式结论”。

> 说明：这是四张卡之外的一个隔离面。四张卡的 agent1 / agent4 边界保持不变。

### 8.4 提示词要求

- 明确告诉模型：这是非正式参考解读，不是正式统计结论；
- 提供每条记录的 card_id、title、headline、关键事实；
- 要求区分“记录中的事实”与“你的解读”；
- 要求不确定时写“不确定”，不要编造；
- 不要求模型输出 JSON；输出自然语言即可；
- 不把原始行或敏感字段放入 prompt。

### 8.5 不保存日志

- 不写 `output/history/interpretations/`；
- 不写数据库；
- 不写浏览器 localStorage；
- 刷新页面后解读消失，需要重新请求；
- 仅保留当前 HTTP 响应。

---

## 9. 状态与失败

| 情况 | 行为 |
| --- | --- |
| 历史索引写失败 | 主结果仍返回；`history_saved=false`；记录不进入索引 |
| 记录详情不存在 | 404 `HISTORY_NOT_FOUND` |
| 索引损坏 | 500 `HISTORY_INDEX_BROKEN`；不静默重建 |
| 面板快照失败 | 记录仍保存；`panel_snapshot=null`；`panel_error` 写明 |
| AI 未配置 | 503 `AI_UNAVAILABLE` |
| AI 调用失败 | 503 `AI_UNAVAILABLE`；不生成假文本 |
| 选择 0 条 | 400 `HISTORY_SELECTION_EMPTY` |
| 选择 >5 条 | 400 `HISTORY_SELECTION_TOO_MANY` |
| 跨数据集 | 400 `HISTORY_DATASET_MISMATCH` |
| 选中 blocked/failed | 400 `HISTORY_NOT_VERIFIED`（历史本身只存 verified） |

---

## 10. 不变量

### 10.1 历史

- 只出现 `verified` 记录；
- 每条记录有唯一 `record_id`；
- 索引条目与记录文件一一对应；
- 记录写入后不可变；
- 记录中不包含原始行 / 原始值 / API Key；
- 面板快照失败不影响记录存在；
- 历史写入失败不影响主结果返回。

### 10.2 AI 解读

- 选择 1–5 条；
- 全部同一数据集指纹；
- 全部 `verified`；
- 不写盘、不进证据、不改记录；
- 页面固定显示边界声明；
- AI 失败时不输出伪造内容。

### 10.3 前端

- 侧边栏不阻断主流程；
- 记录详情只读；
- 面板快照缺失时不自动重算；
- 跨数据集时禁用 AI 按钮；
- 超过 5 条时禁用 AI 按钮。

---

## 11. 测试

### 11.1 后端

- 历史存储：写入、索引、读取、原子替换、损坏索引；
- 记录创建：四张卡各一条；`blocked/failed` 不写；面板快照成功/失败；
- API：列表、详情、404、选择 0/6 条、跨数据集、AI 未配置；
- AI：prompt 不包含原始行/API Key；不落盘；失败返回 503；
- 不变量：历史记录无原始数据；AI 输出不写证据。

### 11.2 前端

- 侧边栏打开/关闭/空状态；
- 点击记录弹窗；
- 多选 1/5/6 条；
- 跨数据集禁用；
- AI 页面渲染、错误、返回；
- 构建通过。

---

## 12. 分期

### 第一期：历史记录

- 存储模块、记录创建、列表/详情 API；
- 侧边栏、只读结果弹窗、面板快照；
- 测试与人工验收。

### 第二期：AI 解读

- 多选、`/api/history/interpret`、AI 页面；
- 同数据集/数量校验；
- 边界声明与失败处理；
- 测试与人工验收。

---

## 13. 版本记录

| 版本 | 日期 | 变更 |
| --- | --- | --- |
| v0.1 | 2026-12-08 | 初稿并定稿：持久化 JSON、只记 verified、面板快照、同一数据集、1–5 条、AI 自由解读但不落盘/不进证据；用户确认 |
