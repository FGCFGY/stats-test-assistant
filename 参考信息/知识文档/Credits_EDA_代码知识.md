# Credits EDA · 代码知识

> 配套文件：`Credits_EDA.ipynb`（本文档只做知识沉淀，不改动 notebook）
> 数据集：GiveMeSomeCredit（Kaggle 信用卡违约预测）
> 首次整理：2026-10-22　｜　拆分独立：2026-10-25　｜　按三大类重构：2026-10-28

**四件套**（2026-11-05 统计原理独立）：

- `Credits_EDA_EDA知识框架.md` —— EDA 11 步流程（1.x）
- `Credits_EDA_EDA统计原理.md` —— 统计原理、检验推导、极值理论（2.x）
- `Credits_EDA_信贷业务知识.md` —— 场景、字段字典、业务指标（2.x）
- `Credits_EDA_代码知识.md`（本文件）—— 基础代码知识 / 重要功能实现 / 易错要点提示

**本文件的三层结构**：

| 一级标题 | 放什么 | 次级标题形态 |
| --- | --- | --- |
| 一、基础代码知识 | 单个函数或方法的用法 | 一个函数一节 |
| 二、重要功能实现 | 用若干函数拼成一个完整功能 | 一个目标功能一节 |
| 三、易错要点提示 | 踩过的坑与排查方法 | 一节一个错误，标题带主方法名 |

---

## 一、基础代码知识

> 本类按**库**分组，库的先后按库名字母序（matplotlib → numpy → pandas → scipy → seaborn → sklearn → statsmodels）；
> 组内按**函数名首字母**排序，排序时忽略 `pd.` / `np.` / `plt.` / `sns.` / `rng.` / `Series.` 这类前缀。

### 1.1 matplotlib

#### `plt.eventplot()`：事件位置图


**是什么**：把每个事件画成一根短线（「刻度痕」），专门用于展示一维事件在轴上的分布。

**函数签名**

```python
Axes.eventplot(positions, orientation='horizontal', lineoffsets=0, linelengths=1,
               linewidths=None, colors=None, alpha=None, linestyles='solid',
               data=None, **kwargs)
```

**参数表**

| 参数            | 取值                                                      | 默认                                        | 说明                                                |
| --------------- | --------------------------------------------------------- | ------------------------------------------- | --------------------------------------------------- |
| `positions`   | 一维数组，或数组的列表                                    | 必填                                        | 事件位置。一维 → 一行痕迹；列表 → 多行            |
| `orientation` | `'horizontal'` / `'vertical'`                         | `'horizontal'`                            | 横向时 positions 映射到 x 轴                        |
| `lineoffsets` | 标量或数组                                                | `0`                                       | 每行痕迹所在的基线坐标；单行时就是「画在哪条 y 上」 |
| `linelengths` | 标量或数组                                                | `1`                                       | 每根痕迹的长度，单位是**数据单位**，不是 pt   |
| `linewidths`  | 标量或数组                                                | `None` → `rcParams['lines.linewidth']` | 线宽，单位 **pt**；越小分辨率越高             |
| `colors`      | 颜色或颜色列表                                            | `None` → 首个颜色（`C0`）              | 颜色                                                |
| `alpha`       | 0 ~ 1                                                     | `None` → 1                               | 透明度，控制叠加的对比度动态范围                    |
| `linestyles`  | `'solid'` / `'dashed'` / `'dotted'` / `'dashdot'` | `'solid'`                                 | 线型                                                |
| `data`        | DataFrame 等                                              | `None`                                    | 允许传表后用列名字符串引用                          |

**返回值**：`EventCollection` 列表（每行一个对象）。

**两个必须记住的坑**

1. **`plt.eventplot` 没有 `ax=` 参数**。多子图必须写 `axes[idx].eventplot(...)`，不能像 `scatter` 那样传 `ax=`。
2. **`linelengths` 是数据单位，`linewidths` 是 pt**。前者控制「痕迹多长」，后者控制「痕迹多粗」，别混。

**单列写法**

```python
miss_pos = np.where(train_set['NumberOfDependents'].isna())[0]

fig, ax = plt.subplots(figsize=(14, 1.6))
ax.eventplot(
    miss_pos,
    orientation='horizontal',   # 横轴 = 行号
    lineoffsets=0,              # 所有痕迹落在 y = 0
    linelengths=0.8,            # 痕迹长度（数据单位）
    linewidths=0.5,             # 线宽 0.5 pt，越细越能分辨
    colors='#1f77b4',
    alpha=0.15                  # 靠重叠自然加深
)
ax.set_yticks([])
ax.set_xlim(0, len(train_set))
ax.set_xlabel('行号')
plt.show()
```

**多列写法（一图多行）**

```python
cols = ['MonthlyIncome', 'NumberOfDependents']
positions = [np.where(train_set[c].isna())[0] for c in cols]

fig, ax = plt.subplots(figsize=(14, 2.4))
ax.eventplot(positions,
             lineoffsets=[0, 1],        # 两行基线分别画在 y=0、y=1
             linelengths=0.8,
             linewidths=0.5,
             alpha=0.15)
ax.set_yticks([0, 1])
ax.set_yticklabels(cols)
ax.set_xlabel('行号')
plt.show()
```

**等价写法**

```python
ax.vlines(miss_pos, 0, 0.8, linewidth=0.5, alpha=0.15)   # 纯 matplotlib，等价
sns.rugplot(x=miss_pos, ax=ax)                           # seaborn 封装（rug = 地毯图）
```

**为什么它比 `scatter` 划算**

- **语义**：一行痕迹就是「这里发生了一次缺失」，不需要再造一个恒为 0 的 y 数组；
- **分辨率**：线宽可以到 0.1 pt，比圆点直径小一个数量级；
- **性能**：内部用 `LineCollection` 批量绘制，几万个事件也不卡。

---


#### `plt.subplots()` 与 `axes.flatten()`：子图网格


```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(ncols=4, nrows=int(m / 4), figsize=(16, int(m / 4) * 3 + 1))
axes = axes.flatten()                 # 二维子图数组拉平成一维，便于按序号取
fig_count = data.columns.get_loc(i)   # 列名 → 列序号，用作子图下标
```

- `plt.subplots(nrows, ncols)` 返回 `(fig, axes)`；只有一行或一列时 `axes` 是**一维数组**，多行多列时是**二维数组**，`.flatten()` 统一成一维最省事。
- `data.columns.get_loc(列名)` 返回该列的位置序号（0 起），正好当 `axes[...]` 的下标。
- 子图数量要 ≥ 要画的变量数，否则 `axes[i]` 越界。


#### `plt.yticks()`：设置 / 隐藏 y 轴刻度


```python
plt.yticks([])
```

- **作用**：传入空列表 → y 轴**一个刻度都不画**（刻度线与刻度标签同时消失）。
- **为什么这里要它**：y 恒为 0，没有任何业务含义；留着 0、0.2、0.4 之类的刻度会让读者误以为 y 是某个真实变量，还白占左侧边距。
- **只隐藏刻度，不隐藏轴线**：想连左侧轴线一起去掉，用 `ax.spines['left'].set_visible(False)`。
- **对称写法**：`plt.xticks([])` 同理；`plt.yticks([0])` 是"只保留 0 这一个刻度"，有时比全隐藏更清楚。
- **多子图要用 `axes[idx].set_yticks([])`**：`plt.yticks` 作用于"当前活跃的轴"，多子图时容易点到错的；面向对象写法（`set_xxx`）才精准。


### 1.2 numpy

#### `default_rng()` 与 `rng.choice()`：随机抽样


##### `rng` 到底是什么（先把这个钉死）

| 名词 | 是什么 | 在你代码里的样子 |
| --- | --- | --- |
| 种子（seed） | 一个整数，只是"配方"，决定随机流从哪开始 | `42` |
| 生成器（rng） | `numpy.random.Generator` **对象**，内部维护一条随机流的状态 | `rng = np.random.default_rng(42)` |
| 方法（choice） | 这个对象上的一个抽样方法 | `rng.choice(...)` |

三句话：

1. **`rng` 不是种子。** 种子只在 `default_rng(42)` 那一刻用了一次，之后再也没出现。
2. **`rng` 是造出来的对象**，内部有一条随机流；每调用一次 `choice`，状态往前走一步。
3. **`rng.choice(...)` 是"对象.方法"**，等价于 `np.random.Generator.choice(rng, ...)`。

类比：**种子是面团**（原料，一次性），**rng 是会自己往前滚的擀面杖**（有状态），**`choice` 是擀一刀**（取一段）。

反证：如果 `rng` 只是种子，那 `rng.choice` 连调 1000 次应该次次相同；实际是次次不同、整体可复现——因为**状态在推进**。这正是它能当 B 次循环里的随机源的原因。

为什么要把它当参数传进函数：

| 理由 | 说明 |
| --- | --- |
| 串成一条流 | `T_obs` 之后造 B 份假数据，全用同一台 rng，可复现 |
| 只改一处 | 想换一批结果，只改 `default_rng(seed)` 的 seed |
| 不被重置 | 若在函数里写 `np.random.seed(42)`，每次调用都回到起点 → B 份假数据全一样 |

##### 完整签名

```python
rng.choice(a, size=None, replace=True, p=None, axis=0, shuffle=True)
```

本机实测（numpy 2.5.4）：

```text
Generator.choice : (self, a, size=None, replace=True, p=None, axis=0, shuffle=True)
np.random.choice : (a, size=None, replace=True, p=None)
```

旧式 `np.random.choice` 少了 `axis` 和 `shuffle` 两个参数（这两个是 numpy 1.20 起加的）。

##### 六个参数逐个讲

| 参数 | 默认值 | 含义 | 本项目取值 | 备注 |
| --- | --- | --- | --- | --- |
| `a` | 必填 | 候选池：整数 `n` 或一维数组 | `n`（行数） | 传整数 = 从 `0..n-1` 抽 |
| `size` | `None` | 抽几个；`None` 返回单个元素，可传元组 | `m`（该列缺失数） | `size > len(a)` 且 `replace=False` 会报错 |
| `replace` | **`True`** | 放不放回 | **`False`** | **默认是有放回**，这一条最容易忘 |
| `p` | `None` | 各元素被抽中的概率，须与 `a` 等长、和为 1 | 不用 | 用了就是"加权抽样" |
| `axis` | `0` | 多维 `a` 时沿哪条轴抽 | 不用 | numpy 1.20+ |
| `shuffle` | `True` | `replace=False` 时是否打乱返回顺序 | 默认 | numpy 1.20+ |

##### `a` 的三种形态（本机实测）

| `a` 传什么 | 从哪抽 | 实测（`default_rng(42)`） | dtype |
| --- | --- | --- | --- |
| 整数 `10` | `arange(10)` 即 `0..9` | `rng.choice(10, 3, replace=False)` → `[9 0 6]` | `int64` |
| 字符串数组 | 数组元素 | `rng.choice(np.array(['a','b','c']), 2)` → `['c' 'c']` | `<U1` |
| 浮点数组 | 数组元素 | `rng.choice(np.array([1.5,2.5,3.5]), 2)` → `[2.5 1.5]` | `float64` |
| pandas Series | 先转 ndarray | `rng.choice(pd.Series([10,20,30], index=list('xyz')), 2)` → `array([20, 20])` | **索引丢失** |

注意 `['c' 'c']` 出现了重复——因为**默认 `replace=True`**。这一眼就能看出"默认是有放回"。

##### `replace` × `p` 四种组合

| `replace` | `p` | 行为 | 典型用途 |
| --- | --- | --- | --- |
| `True`（默认） | `None` | 等概率**有放回** | bootstrap、模拟掷骰子 |
| `False` | `None` | 等概率**无放回** | **本项目：抽 m 个缺失位置（超几何）** |
| `True` | 有值 | 按权重有放回 | 按违约率加权抽样 |
| `False` | 有值 | 按权重无放回 | 不等概率抽样（逐次抽、抽后更新权重） |

`p` 实测：`rng.choice(3, size=5, p=[0.1,0.2,0.7])` → `[2 2 2 1 2]`（概率 0.7 的那个被抽中 4 次）。

##### 返回值与 dtype

| `size` | 返回 | 实测 |
| --- | --- | --- |
| `None`（默认） | **单个元素** | `rng.choice(10)` → `0`，numpy 2.x 里整数池返回的是 **Python `int`**，不是 `np.int64` |
| `3` | 长度 3 的 ndarray | `array([3, 5, 4])` |
| `(2, 3)` | 二维 ndarray | `.shape == (2, 3)` |

dtype 跟 `a` 走：整数池 → `int64`，浮点数组 → `float64`，字符串数组 → `<U1`。

##### 与 `np.random.choice` 的区别

| | `rng.choice`（新式） | `np.random.choice`（旧式） |
| --- | --- | --- |
| 随机源 | 独立的 `Generator` 对象 | 全局 `RandomState` |
| 种子怎么给 | `np.random.default_rng(seed)` | `np.random.seed(seed)` |
| 额外参数 | `axis`、`shuffle` | 无 |
| 影响范围 | 只受自己这台 rng 影响 | 全局状态，别处一调结果就变 |
| 建议 | **本项目统一用这个** | 只在读老代码时遇到 |

##### 三兄弟分工（都容易混）

| 写法 | 放回 | 结果会重复吗 | 用途 |
| --- | --- | --- | --- |
| `rng.choice(n, size=m, replace=False)` | 否 | 不会 | 抽 m 个位置（置换） |
| `rng.permutation(n)` | 否 | 不会，一次洗完整副牌 | 整列 / 整组洗牌 |
| `rng.integers(0, n, size=m)` | **是** | 会重复 | bootstrap |

性能：`replace=False` 且 `size` 接近候选总数时，`permutation` 更快；`size` 远小于总数时，`choice` 内部用 Floyd 算法，只做 O(size) 次抽取。

##### 一句话记忆

**种子造出 rng，rng 内部有状态，`choice` 只是它的方法；想不放回，必须自己写 `replace=False`。**

---

---


#### `np.count_nonzero()`：数非零个数


对 0/1 序列的差分，三种写法等价：

| 写法 | 结果 | 说明 |
| --- | --- | --- |
| `np.count_nonzero(d)` | 4 | **最快**，只判「≠ 0」，`+1` 与 `−1` 一视同仁 |
| `np.abs(d).sum()` | 4 | 取绝对值再求和，多一步临时数组 |
| `(d != 0).sum()` | 4 | 等价，多一次比较产生临时布尔数组 |

**关键理解**：`count_nonzero` 既不是「数正数」也不是「求和」，它数的是**非零元个数**。因为 diff 的非零值只可能是 `+1` 或 `−1`，所以「非零个数」就等于「断点个数」，绝对值被隐式承担了。

反过来也要记住：**数组里混进 `NaN` 就会被误算成断点**（`count_nonzero([nan]) == 1`）。所以上一步用 `isnull()` 生成的干净 bool 序列很重要。


#### `np.diff()`：numpy 的差分


**签名**

```python
np.diff(a, n=1, axis=-1, prepend=<no value>, append=<no value>)
```

**核心定义**（一维、`n=1`）

```text
out[i] = a[i+1] − a[i]        i = 0, 1, ..., len(a)−2
输出长度 = len(a) − 1
```

**一维例子**

```python
a = np.array([0, 1, 1, 0, 0, 0, 1, 0])
np.diff(a)      # [ 1  0 -1  0  0  1 -1]   长度 7
```

**参数一览**

| 参数 | 作用 | 例子（实测输出） |
| --- | --- | --- |
| `n` | 差几次，输出长度再减 `n−1` | `np.diff(np.arange(5), n=2)` → `[0 0 0]` |
| `axis` | 沿哪个轴差，默认最后一维 | 二维时 `axis=0` 竖着差、`axis=1` 横着差 |
| `prepend` | 在前面补一个值，长度回到 n | `np.diff(np.arange(5), prepend=0)` → `[0 1 1 1 1]` |
| `append` | 在后面补一个值 | `np.diff(np.arange(5), append=0)` → `[1 1 1 1 -4]` |

- `n` 的几何含义：一阶差分是「斜率」，二阶差分是「斜率的变化」。`np.arange(5)` 匀速上升，一阶差分全是 1，二阶差分全是 0（没有加速度）。
- `prepend` / `append` 的用处：想让输出与原数组**等长**时用它，比借用 `Series.diff()` 更可控、也没有 `NaN`。


#### `np.full()`：按形状填满同一个值


**一句话**：告诉它"要多大、填什么"，它造一个全同值的数组出来。

```python
np.full(shape, fill_value, dtype=None, order='C')
```

| 参数 | 含义 | 默认 |
| --- | --- | --- |
| `shape` | 形状：整数（一维长度）或元组（多维） | 必填 |
| `fill_value` | 要填的值；也可以是一个数组（会广播） | 必填 |
| `dtype` | 元素类型；不写就从 `fill_value` 推 | `None` |
| `order` | 内存排布，`'C'` 行优先 / `'F'` 列优先 | `'C'` |

**最小例子**

```python
np.full((2, 3), 7)
# [[7 7 7]
#  [7 7 7]]

np.full(5, 3.14)              # [3.14 3.14 3.14 3.14 3.14]
np.full(3, 'x')               # ['x' 'x' 'x']      dtype '<U1'
np.full(3, 1)                 # [1 1 1]            dtype int64
np.full(3, 1, dtype=float)    # [1. 1. 1.]         显式指定就变 float
np.full((2, 3), [1, 2, 3])    # 每行都是 [1 2 3]   fill_value 会广播
np.full(3, [1, 2, 3])         # [1 2 3]            形状刚好对上时直接铺
```

**四个近亲怎么分工**

| 函数 | 填什么 | 典型用途 |
| --- | --- | --- |
| `np.zeros(shape)` | 全 0 | 初始化累加器 |
| `np.ones(shape)` | 全 1 | 造掩码 / 权重 |
| `np.full(shape, v)` | 任意值 `v` | 本项目造"均匀期望频数" |
| `np.full_like(a, v)` | 形状和 `dtype` 都照抄 `a` | 要跟 `a` 完全对齐时 |

**两个坑**

1. **`shape` 必须是整数或整数元组**：`np.full(3.5, 1)` 报 `TypeError: expected a sequence of integers or a single integer, got '3.5'`。
2. **`np.full_like` 会连 `dtype` 一起照抄**，填小数会被截断：

```python
np.full_like(np.array([1, 2]), 0.5)     # [0 0]          int 数组 → 0.5 被截成 0
np.full_like(np.array([1., 2.]), 0.5)   # [0.5 0.5]      float 数组才保得住
```

要保留小数，用 `np.full(a.shape, 0.5)` 或显式传 `dtype=float`。

**本项目里的用法**

```python
E = w * p                        # 每箱期望缺失 29.22
exp_freq = np.full(K, E)         # 1000 个 29.22

# 写法二：np.full(K, obs.sum() / K)
# obs.sum() = m，所以 m/K = p·n/K = w·p，两种写法数值上等价
```

- **为什么期望是"均匀"的**：位置层筛查的零假设是"缺失均匀散布在整段行号上"，所以每个箱的期望个数都得是同一个数。
- **为什么用 `np.full` 而不是直接传标量**：`chisquare(f_exp=10)` 确实也能广播，但写出 `K` 个数与 `obs` 形状显式对齐，读代码时一眼能看出"每个箱一个期望值"，以后要换成非均匀期望也只需改这一行。
- **`Σf_exp = Σf_obs` 的数值细节**：`np.full(K, m / K).sum()` 在本项目量级上正好回到 `29221.0`；即使有 `1e-12` 级误差，scipy 的 `1.5e-8` 相对容差也会放行，不会误报 `ValueError`。
- **开销**：和 `np.zeros` 同一量级，1,000 个数可以忽略；只有上亿元素时才需要关心"先分配再填"的成本。

**一句话记忆**：`np.full(shape, v)` = "照这个形状，全填 v"；形状给整数或元组，类型不给就跟着 `v` 走，`full_like` 则跟着原数组走。


#### `np.histogram()`：按箱边界数频数


**一句话**：给它一群数和一组箱边界，它告诉你**每个箱里落了多少个**，并把边界原样还给你。它只数、不画图。

```python
hist, edges = np.histogram(a, bins=10, range=None, density=False, weights=None)
```

| 参数 / 返回              | 含义                                                                             | 默认                                    |
| ------------------------ | -------------------------------------------------------------------------------- | --------------------------------------- |
| `a`                    | 待统计的一维数据（列表、`ndarray`、`Series.to_numpy()` 都行）                | 必填                                    |
| `bins`                 | 箱的划法：整数 = 等宽切几箱；数组 = 直接用这组边界；字符串 = 让 numpy 自动定箱数 | `10`                                  |
| `range`                | **只在 `bins` 是整数时生效**，指定统计区间 `(min, max)`                | `None` = 用 `a.min()` / `a.max()` |
| `density`              | `True` 时返回概率**密度**（面积为 1），不是个数                          | `False`                               |
| `weights`              | 给每个数配权重，箱高 = 权重之和（此时返回浮点）                                  | `None`                                |
| `hist`（第 1 个返回）  | 每箱频数，长度 = 箱数                                                            | `int64`                               |
| `edges`（第 2 个返回） | 箱边界，长度 = **箱数 + 1**                                                | 原样返回你传入的边界                    |

**最小例子：什么都不指定**

```python
np.histogram([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
# (array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
#  array([0. , 0.9, 1.8, 2.7, 3.6, 4.5, 5.4, 6.3, 7.2, 8.1, 9. ]))
```

`bins` 没给 → 默认切 10 箱，区间取 `[0, 9]`，箱宽 `0.9`。注意边界是**由数据自己算出来的**：换一批数据，边界全变。

想固定箱数和区间，就显式给 `range`：

```python
np.histogram([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], bins=5, range=(0, 10))
# (array([2, 2, 2, 2, 2]), array([ 0.,  2.,  4.,  6.,  8., 10.]))
```

箱宽 = `(10 − 0) / 5 = 2`。`range` 只对整数 `bins` 有用；`bins` 是数组时它是**摆设**，实测 `np.histogram([1,2,3], bins=[0,2,4], range=(0,100))` 仍返回 `[1 2]`。

**`bins` 的三种给法**

| 给法       | 写法            | 边界由谁定                                | 什么时候用                                 |
| ---------- | --------------- | ----------------------------------------- | ------------------------------------------ |
| 整数       | `bins=20`     | numpy 按 `a.min()` / `a.max()` 等宽切 | 快速看形状；**结果不可跨数据集比较** |
| 边界数组   | `bins=edges`  | 你给，numpy 原样用                        | 要固定口径（本项目）；箱宽可以不等         |
| 规则字符串 | `bins='auto'` | numpy 按数据量 / 离散度自动定             | 探索阶段，箱数不固定                       |

规则字符串实测：

```python
cnt, e = np.histogram([1, 2, 3, 4, 5, 6], bins='auto')
cnt   # [2 1 1 2]
e     # [1.   2.25 3.5  4.75 6.  ]
```

**返回值的顺序和长度**

- 顺序是**先频数、后边界**，接反了后面的计算全错：`cnt, edges = np.histogram(...)`。
- `len(edges) == len(cnt) + 1`。K 个箱需要 K+1 条边界，和上一节 `linspace` 的 `K + 1` 是同一件事。

**区间开闭：左闭右开，最后一箱右闭**

```python
edges = np.linspace(0, 100, 5)                          # [  0.  25.  50.  75. 100.]
np.histogram([0, 24.9, 25, 74.9, 75, 99.9, 100], bins=edges)[0]
# [2 1 1 3]
#   0, 24.9        → 第 1 箱 [0, 25)
#   25             → 第 2 箱 [25, 50)
#   74.9           → 第 3 箱 [50, 75)
#   75, 99.9, 100  → 第 4 箱 [75, 100]，末箱右闭，100 才进得来
```

这对位置层筛查很关键：`pos` 的取值范围是 `0 ~ n−1`。边界取 `np.linspace(0, n, K + 1)`（**不是 `n−1`**），首箱 `[0, w)` 才收得下 `0`，末箱 `[n−w, n]` 才收得下 `n−1`，两头都不漏。

**越界值直接丢掉，且不报错**

```python
np.histogram([-1, 0, 5, 10, 11], bins=[0, 5, 10])
# (array([1, 2]), array([ 0,  5, 10]))
```

`-1` 和 `11` 在边界外，**没有计数、也不报错**：`0` 落在 `[0, 5)`，`5` 和 `10` 落在末箱 `[5, 10]`。

所以边界必须覆盖数据的真实范围，否则 `hist.sum()` 会**小于**样本量。这正是本项目 `assert obs.sum() == m` 要防的事。

**`density=True`：换成概率密度，不是"比例"**

```python
h, e = np.histogram([0, 1, 2, 3], bins=2, range=(0, 4), density=True)
h                       # [0.25 0.25]
np.diff(e)              # [2. 2.]
(h * np.diff(e)).sum()  # 1.0     ← 面积合计 = 1
```

- `density=False`：箱高是**个数**。
- `density=True`：箱高是**密度**，满足 `Σ 高 × 宽 = 1`。箱很窄时密度可以大于 1，所以它不是"占比"；要占比就用 `density=False` 的结果再除以 `hist.sum()`。

**`weights`：加权计数**

```python
np.histogram([1, 2, 3], bins=[0, 2, 4], weights=[0.5, 0.5, 1.0])
# (array([0.5, 1.5]), array([0, 2, 4]))
```

给了权重，返回值就变浮点。EDA 阶段一般用不上，只有"按某字段加权看分布"时才会碰。

**本项目里的用法**

```python
obs = np.histogram(pos, bins=edges)[0].astype(float)
assert obs.sum() == m
```

- `[0]` 取第一个返回值 = 每箱缺失行数；边界 `edges` 已经算好，不需要再要一遍。
- `pos` 是缺失行的行号数组，所以"哪个箱高"就等于"缺失集中在哪一段行号"。
- `.astype(float)` 不是必须的（后面 `obs - E` 会自动升成浮点），写上只是让类型一目了然。
- `assert obs.sum() == m` 检查"没有点掉在边界外"，对应上面「越界值直接丢掉」那条。
- 但它**抓不到"箱数被重划"**：若误把 `bins=K`（整数）传进去，numpy 会自己重划边界，`obs.sum()` 仍等于 `m`。所以要再补 `assert len(obs) == K` 与 `assert abs(edges[-1] - n) < 1e-9`。

**五个坑**

1. **返回顺序**：先 `hist` 后 `edges`，接反不报错但结果全错。
2. **整数 `bins` 的边界由数据决定**：同一段代码换个数据集，箱边界就变，结果不可比。要固定口径就显式传边界数组。
3. **整数 `bins` + 数据里有 `NaN` → 直接报错**：

```python
np.histogram([1, np.nan, 3], bins=4)
# ValueError: autodetected range of [nan, nan] is not finite
```

传显式边界就没事（`NaN` 被静默丢弃，返回 `[1 1]`）。所以"先 `dropna` 再 `histogram`"和"给死边界"，二选一。

4. **`bins` 必须单调递增、且必须一维**：

```python
np.histogram([1, 2, 3], bins=[0, 3, 1])
# ValueError: `bins` must increase monotonically, when an array
np.histogram([1, 2, 3], bins=np.array([[0, 1], [1, 2]]))
# ValueError: `bins` must be 1d, when an array
```

5. **造边界时别用 `dtype=int`**（`linspace` 那节已记）：`np.linspace(0, 1, 4, dtype=int)` → `[0 0 0 1]`，前两箱直接空掉。

**五个"分箱"工具别混**

| 工具                              | 返回什么                      | 区间规则                                 | 适合                                           |
| --------------------------------- | ----------------------------- | ---------------------------------------- | ---------------------------------------------- |
| `np.histogram`                  | 频数数组 + 边界数组（不画图） | 左闭右开，末箱右闭                       | 要**拿到数字**继续算（卡方、`max\|z\|`） |
| `plt.hist`                      | 直接画柱子                    | 同上（内部就是调 `np.histogram`）      | 快速看形状                                     |
| `sns.histplot`                  | 画图，可叠 KDE                | 同上                                     | 要好看的分布图                                 |
| `pd.cut`                        | 每行所属区间（Categorical）   | **左开右闭**，默认把最小值丢掉     | 要给每行打"箱标签"                             |
| `Series.value_counts(bins=...)` | 每箱计数（Index 是区间）      | 左开右闭，且**悄悄把首边界往外挪** | 快速看计数，但边界不是你给的那个               |

同一组数、同一组边界的实测差异：

```python
s = pd.Series([0, 24.9, 25, 74.9, 75, 99.9, 100])
b = [0, 25, 50, 75, 100]

np.histogram(s.to_numpy(), bins=b)[0]
# [2 1 1 3]              0 和 24.9 都在第 1 箱

pd.cut(s, bins=b).value_counts().sort_index()
# (0, 25]      2         ← 0 被丢掉（左开右闭），24.9 和 25 在第 1 箱
# (25, 50]     0
# (50, 75]     2
# (75, 100]    2

s.value_counts(bins=b).sort_index()
# (-0.001, 25.0]    3    ← 首边界被悄悄挪成 -0.001，0 又回来了
# (25.0, 50.0]      0
# (50.0, 75.0]      2
# (75.0, 100.0]     2
```

同一组数据，三个工具给出 `[2 1 1 3]` / `2 0 2 2` / `3 0 2 2` 三种结果。**分箱类统计一定要写清用的是哪个工具**——这就是"口径"最容易被忽略的地方。

**一句话记忆**：`np.histogram` 只数不画，返回"频数 + 边界"；`bins` 给数组就完全听你的，给整数就听数据的；左闭右开、末箱右闭、越界丢掉。


#### `rng.integers()`：在整数半开区间里抽数，允许重复

最小可运行：

```python
import numpy as np

rng = np.random.default_rng(42)          # 同一台 rng 同一种子，结果才能复现

rng.integers(0, 5, size=10)              # 半开区间 [0, 5)：只出 0..4，5 永远不出现
rng.integers(5, size=10)                 # 只给一个数 = high，low 自动补 0
rng.integers(0, 5, size=10, endpoint=True)   # 闭区间 [0, 5]：5 也会出现
rng.integers(0, 5)                       # size 省略 → 返回一个标量，不是数组
```

参数与返回值：

| 参数 | 默认值 | 含义 | 备注 |
| --- | --- | --- | --- |
| `low` | 必填 | 下界 | 可为负 |
| `high` | `None` | 上界，**默认取不到** | 传 `None` 时 `low` 被当成 `high`，下界回落到 0 |
| `size` | `None` | 抽几个；可传元组 | `None` → 标量；`(2, 3)` → 二维数组 |
| `dtype` | `np.int64` | 结果整数类型 | 上界超出该类型范围直接报错 |
| `endpoint` | `False` | 是否包含 `high` | 设 `True` 后取值个数变成 `high - low + 1` |

| `size` | 返回 |
| --- | --- |
| `None` | 单个 `np.int64` 标量，不是 ndarray |
| 整数 | 长度等于 `size` 的 ndarray，**元素可以重复** |
| 元组 | 对应形状的 ndarray |

本机实测（numpy 2.5.4，`default_rng(42)`）：

| 调用 | 输出 |
| --- | --- |
| `rng.integers(0, 5, 10)` | `array([0, 3, 3, 2, 2, 4, 0, 3, 1, 0])` |
| 另起一台同种子 rng 再抽一次 | 同上，逐位相同 |
| `rng.integers(0, 5, 10, endpoint=True)` | `array([0, 4, 3, 2, 2, 5, 0, 4, 1, 0])`，`5` 出现了 |
| `rng.integers(5, size=8)` | `array([2, 4, 3, 3, 3, 3, 2, 0])` |
| `rng.integers(0, 1, size=5)` | `array([0, 0, 0, 0, 0])` |
| `rng.integers(0, 5)` | `np.int64(1)` |
| `rng.integers(0, 5, size=(2, 3))` | `array([[4, 3, 3], [2, 4, 2]])` |
| `rng.integers(-3, 4, size=6)` | `array([0, 3, -3, 3, 2, -2])` |
| `rng.integers(0, 5, size=3).dtype` | `dtype('int64')` |
| `rng.integers(0, 5, size=3, dtype=np.int8).dtype` | `dtype('int8')` |
| `rng.integers(0, 300, size=3, dtype=np.int8)` | `ValueError: high is out of bounds for int8` |
| `rng.integers(0, 0)` | `ValueError: high <= 0` |

`n = 100000` 时有放回抽 `n` 个的实测：`len(np.unique(rng.integers(0, n, n)))` → `63249`，占 `0.6325`，剩下约 36.75% 的下标一次都没被抽到。这就是「有放回」在数字上的样子。

五个要点：

| 要点 | 说明 |
| --- | --- |
| `high` 是开区间的端点 | `integers(0, 1)` 只会出 `0`，永远抽不到 1；要含 1 得写 `integers(0, 2)` 或 `endpoint=True` |
| 只给一个数不是「上下界」 | `integers(5)` 等价 `integers(0, 5)`，不是「从 5 到无穷」；`low >= high` 直接 `ValueError: high <= 0` |
| `endpoint=True` 会改概率 | 取值个数从 `high-low` 变 `high-low+1`，每个值概率从 `1/(high-low)` 变 `1/(high-low+1)`，别混着用 |
| `size=None` 返回标量 | 后面要接 `[idx]` 索引时，标量会报 `TypeError`，要么显式写 `size=1`，要么写成 `[rng.integers(n)]` |
| 无放回不能用它 | 它天生有放回；无放回用 `rng.choice(n, size=m, replace=False)` 或 `rng.permutation(n)[:m]`（分工见 `rng.choice()` 的三兄弟表） |

与旧式 `np.random.randint` 的差别：

| | `rng.integers` 新式 | `np.random.randint` 旧式 |
| --- | --- | --- |
| 随机源 | 独立 `Generator` 对象 | 全局 `RandomState` |
| 默认 dtype | `int64` | 平台整型，本机实测给的是 `int32` |
| `endpoint` | 有 | 无 |
| 建议 | 统一用这个 | 只在读老代码时遇到 |

拿它当行号下标（bootstrap 抽行的写法）：

```python
idx = rng.integers(0, n, n)   # 有放回抽 n 个行号，等价于 integers(n, size=n)
x[idx]                        # 花式索引：长度仍是 n，但部分行重复、部分行缺席
```

特征与标签必须用**同一个** `idx` 去切，配对才不被打散。

记忆点：**`integers(low, high, size)` 是半开区间、允许重复、返回整数；`rng.integers(0, n, n)` 就是「有放回抽 n 行的行号」那一句，默认取不到 `high`。**


#### `np.inf`：无穷大，分箱时用来封住两端

**一句话**：`np.inf` 是浮点的正无穷，`-np.inf` 是负无穷；本项目里它几乎只干一件事——当分箱边界，让「所有更大的值」落进最后一箱。

```python
np.inf > 1e308          # True
np.isinf(np.inf)        # True
np.isinf([1, np.inf])   # array([False,  True])
-np.inf < -1e308        # True
```

**为什么分箱离不开它**：`pd.cut` 是左闭右开，最后一个边界若写成数据的最大值，`x` 恰好等于最大值时会落到区间外变成 `NaN`。换成 `np.inf` 就不存在「最大」这个上限：

```python
pd.cut(s, bins=[0, 1, 5, 10, np.inf], right=False)   # 最后一箱是 [10, inf)
```

**反直觉的一处**：`[a, np.inf)` 是**左闭右开**，真正的 `np.inf` 值不满足 `< inf`，反而装不进去：

| 值 | `bins=[0, np.inf]`，`right=False` | 同边界，`right=True` |
| --- | --- | --- |
| `1.0` | 0 号箱 | 0 号箱 |
| `np.inf` | `NaN` | 0 号箱 |

实测第一列得到 `[0.0, nan]`。所以数据里真有 `inf` 时，先 `replace([np.inf], np.nan)` 再分箱，或者右端点改用 `np.finfo(float).max`。与 3.26 是同一条线：`inf` 混进数值列，`quantile` / `clip` / 分箱都会静默失效。

**`np.inf` 只能在首尾**：中间放 `inf` 会切出 `[inf, x)` 这种空区间，箱里永远没人。

**记忆点**：`np.inf` 当边界是「兜大值」的标准写法，但它兜不住 `inf` 本身，因为区间右侧是开的；`inf` 要单独处理掉，别指望分箱器收留它。


#### `np.issubdtype()`：判断 dtype 属于哪一族


- 一句话：**numpy 版的 `isinstance`**，判断 `arg1` 这个具体 dtype 是否属于 `arg2` 这个"类型族"。
- 返回 `bool`；只有 `arg2` 不是可解释的 dtype 时才抛异常。
- `arg1` 可以是具体 dtype（`data[i].dtype`）、dtype 字符串（`'int64'`）或类型类（`np.float64`）；`arg2` 通常写抽象父类（`np.number` / `np.integer` / `np.floating`）。

**numpy 数值类型族谱**

| 层级                                  | 代表类型                     | 含义                 |
| ------------------------------------- | ---------------------------- | -------------------- |
| `np.number`                         | 所有数值类型的总类           | 下面所有类型都属于它 |
| ├ `np.integer`                     | int8/16/32/64、uint8~uint64  | 整数                 |
| │ ├ `np.signedinteger`            | int8~int64                   | 有符号整数           |
| │ └ `np.unsignedinteger`          | uint8~uint64                 | 无符号整数           |
| └ `np.inexact`                     | float16/32/64、complex64/128 | 浮点与复数           |
| &nbsp;&nbsp;├ `np.floating`        | float16/32/64                | 浮点数               |
| &nbsp;&nbsp;└ `np.complexfloating` | complex64/128                | 复数                 |

`np.bool_`、`datetime64`、`object`、`str_` 都**不在** `np.number` 之下。

**实测结果**

| 写法                                                     | 结果      | 说明                                               |
| -------------------------------------------------------- | --------- | -------------------------------------------------- |
| `np.issubdtype(np.dtype('int64'), np.number)`          | `True`  | int64 是 number 的子类                             |
| `np.issubdtype(np.dtype('float32'), np.number)`        | `True`  | float32 也算，不像字符串比较只认 float64           |
| `np.issubdtype(np.dtype('bool'), np.number)`           | `False` | 布尔不是数值                                       |
| `np.issubdtype(np.dtype('O'), np.number)`              | `False` | object（字符串/混合类型）不是数值                  |
| `np.issubdtype(np.dtype('datetime64[ns]'), np.number)` | `False` | 时间不是数值                                       |
| `np.issubdtype(np.dtype('int64'), np.integer)`         | `True`  | 第二参数可以写更具体的族                           |
| `np.issubdtype(np.dtype('float64'), np.integer)`       | `False` | 浮点不是整数                                       |
| `np.issubdtype('int64', np.number)`                    | `True`  | 第一参数允许直接传字符串                           |
| `isinstance(np.dtype('int64'), np.number)`             | `False` | dtype 实例不是 number 实例，不能用 isinstance 代替 |

**为什么不直接写 `dtype in ['int64','float64']`**

| 写法                                | 覆盖 int32 / float32 | 覆盖 uint | 依赖隐式字符串比较              | 可读性               |
| ----------------------------------- | -------------------- | --------- | ------------------------------- | -------------------- |
| `dtype in ['int64','float64']`    | ❌                   | ❌        | ✅（dtype == 字符串 返回 True） | 像枚举               |
| `np.issubdtype(dtype, np.number)` | ✅                   | ✅        | ❌                              | 直接表达"是不是数字" |

**两个必须知道的坑**

1. **pandas 可空类型会报错**：`Int64` / `Float64`（首字母大写）是 pandas 扩展 dtype，不是 numpy dtype。
   `np.issubdtype(pd.Int64Dtype(), np.number)` → `TypeError: Cannot interpret 'Int64Dtype()' as a data type`。
   本项目列是普通 `int64/float64`，没问题；以后若用了可空类型，改用 `pd.api.types.is_numeric_dtype(data[i])`。
2. **`np.number` 不包含 bool**：布尔列会被判为"非数值"，进入离散分支——对本函数是合理的（0/1 本来就是少值离散）。


#### `np.linspace()`：按份数等间距造数


**一句话**：给起点、终点和**要几个点**，返回中间均匀分布的这些点。

> 拼写是 `linspace`（**lin**ear **space**，线性间隔），不是 `linespace`。

```python
np.linspace(start, stop, num=50, endpoint=True, retstep=False, dtype=None)
```

| 参数         | 含义                           | 默认                   | 说明                                                                       |
| ------------ | ------------------------------ | ---------------------- | -------------------------------------------------------------------------- |
| `start`    | 起点                           | 必填                   | 一定会被包含                                                               |
| `stop`     | 终点                           | 必填                   | 默认被包含（见 `endpoint`）                                              |
| `num`      | **要几个点**（不是几段） | `50`                 | 必须是整数                                                                 |
| `endpoint` | 是否包含终点                   | `True`               | `False` 时 `stop` 变成开区间右端，点间距变为 `(stop − start) / num` |
| `retstep`  | 是否返回步长                   | `False`              | `True` 时返回 `(数组, 步长)` 二元组                                    |
| `dtype`    | 输出类型                       | `None`（→ float64） | 造箱边界时**不要**设成 `int`，见坑 3                               |

**实测（本机 NumPy 2.5.4）**：

```python
np.linspace(0, 10, 5)                  # [ 0.   2.5  5.   7.5 10. ]
np.linspace(0, 10, 5, endpoint=False)  # [0. 2. 4. 6. 8.]
np.linspace(0, 10, 5, retstep=True)    # (array([0., 2.5, 5., 7.5, 10.]), 2.5)
np.linspace(0, 10, 3, dtype=int)       # [ 0  5 10]
np.linspace(0, 1, 1)                   # [0.]            只返回起点
np.linspace(0, 1, 0)                   # []              空数组
np.linspace(5, 5, 4)                   # [5. 5. 5. 5.]
np.linspace(10, 0, 5)                  # [10. 7.5 5. 2.5 0.]   可以倒着来
len(np.linspace(0, 1))                 # 50，num 的默认值
```

**和 `np.arange` 的三个区别**

| 维度         | `np.linspace(a, b, num)`                   | `np.arange(a, b, step)`                  |
| ------------ | -------------------------------------------- | ------------------------------------------ |
| 你给的是什么 | **份数**（要几个点）                   | **步长**（每步跨多少）               |
| 是否含终点   | 由 `endpoint` 决定，默认含                 | **默认不含** `b`                   |
| 端点精度     | 首尾一定精确等于 `start` / `stop`        | 浮点累加会有误差，末点可能多一个或少一个   |
| 适合场景     | 要**确定的点数**（箱边界、画曲线的 x） | 要**确定的步长**（按 1000 取整采样） |

浮点坑实测：

```python
np.arange(0, 1, 0.1)        # [0. 0.1 ... 0.9]，只有 10 个点
np.arange(0, 1, 0.1)[-1]    # 0.9，永远到不了 1.0
len(np.arange(0, 1, 0.1))   # 10 —— 直觉上"10 段应该有 11 个点"

np.linspace(0, 1, 11)[-1]   # 1.0，精确落在终点
```

要用 `arange` 切 N 段，正确写法是 `np.arange(N + 1) / N`，或者干脆换 `linspace`。

**本项目里的用法：造分箱的箱边界**

位置层筛查（见《Credits_EDA_EDA统计原理.md》2.1）：

```python
edges = np.linspace(0, n, K + 1)     # K+1 个端点 → K 个箱
```

- **为什么是 `K + 1` 而不是 `K`**：箱是"两个端点之间的一段"，K 段需要 K+1 条边界，就像 K 个格子需要 K+1 条竖线。
- **首尾正好是 `0` 和 `n`**：`linspace` 保证第一个点 = 0、最后一个点 = n，所以最后一个箱能覆盖到最后一行 `n − 1`。
- **箱宽严格相等**：每段都是 `n / K`，不受浮点累加影响。
- **`np.histogram` 的最后一箱右闭** `[b[-2], b[-1]]`，其余箱左闭右开。

实测（`edges = np.linspace(0, 100, 5)` → 4 个箱）：

```python
edges                      # [  0.  25.  50.  75. 100.]
len(edges) - 1             # 4

np.histogram([0, 24.9, 25, 74.9, 75, 99.9, 100], bins=edges)[0]
# [2 1 1 3]
#   0, 24.9      → 第 1 箱
#   25           → 第 2 箱
#   74.9         → 第 3 箱
#   75, 99.9, 100 → 第 4 箱（右闭，100 也进得来）
```

**为什么不用 `np.arange(0, n + 1, n / K)`**：步长 `n / K` 是浮点数，累加到最后可能得到 `n + 1e-12` 或 `n − 1e-12`，端点个数就不再是 K+1，箱数跟着错。`linspace` 是先定首尾再均分，不存在这个问题。

**三个坑**

1. **`num` 必须是整数**：`np.linspace(0, 10, 2.5)` 报 `TypeError: 'float' object cannot be interpreted as an integer`；`num=-1` 报 `ValueError: Number of samples, -1, must be non-negative.`
2. **`num` 是"点的个数"，不是"段数"**：要切 100 个箱就写 `num=101`，差 1 就少一个箱。
3. **造箱边界时别设 `dtype=int`**：它会先把浮点结果取整，容易造出**重复边界**，箱子直接退化：

```python
np.linspace(0, 1, 4, dtype=int)      # [0 0 0 1]   三条边界都是 0
cnt, e = np.histogram([0.2, 0.5, 0.8], bins=np.linspace(0, 1, 4, dtype=int))
cnt                                  # [0 0 3]     前两箱是空的
```

**一句话记忆**：`linspace` 给**份数**，`arange` 给**步长**；端点要精确、点数要固定，就用 `linspace`。


#### `np.where()`：取出满足条件的位置


```python
miss_pos = np.where(train_set[col].isna())[0]
```

- **作用**：返回**满足条件的元素所处的位置下标**，不是元素的值。
- **为什么末尾有 `[0]`**：`np.where` 返回的是**元组**。一维输入时里面只有一个数组，形如 `(array([12, 57, 903, ...]),)`，`[0]` 把那个数组取出来。
- **二维输入时**：`np.where(二维条件)` 返回 `(行下标数组, 列下标数组)` 两个数组。
- **三种"取缺失行"的写法对比**：

| 写法                     | 返回什么                      | 是否带原索引 |
| ------------------------ | ----------------------------- | ------------ |
| `df[df['col'].isna()]` | 缺失行子集（整行数据）        | 是           |
| `df.index[mask]`       | 原索引标签                    | 是           |
| `np.where(mask)[0]`    | **位置**（0, 1, 2, …） | 否           |

- **什么时候必须用它**：画图、切片、需要"第几个"而不是"标签是几"的场景；索引不连续或非数字时最稳。
- **另一种用法（三参数）**：`np.where(条件, 真值, 假值)` 是向量化的 if-else，和这里的两参数版本完全是两回事，别混。


#### `np.zeros_like()`：造一个同形状的全 0 数组


```python
plt.scatter(miss_pos, np.zeros_like(miss_pos), s=2, alpha=0.3)
```

- **作用**：按给定数组的**形状和 dtype** 生成一个全 0 数组；这里得到"和 `miss_pos` 一样长、全是 0"的一维数组。
- **长度该对齐谁**：对齐 `len(miss_pos)`（**点的个数**），不是数据集行数。`scatter` 要求 x、y 长度相等，而点数 = 缺失行数；没缺失的行本来就不画点。
- **不会把图压短**：坐标轴范围由 x 的 min~max 决定（0 ~ 149,390），y 的长度不影响横轴跨度。想硬顶到表尾可加 `plt.xlim(0, len(df))`。
- **0 只是习惯值**：换成任何常数，图完全一样（`alpha` 决定它是"芝麻"而不是"桌布"，缺失率 100% 时才会是实心线）。
- **等价写法**：`np.zeros(len(miss_pos))`、`[0] * len(miss_pos)`、`np.full_like(miss_pos, 0)`。
- **为什么不用 `miss_pos` 当 y**：那会把所有点放到 y = x 的斜线上，属于"一个变量画两个轴"的退化图，详见 3.7。
- **dtype 细节**：`zeros_like(int 数组)` 得到 `int64`，`zeros_like(float 数组)` 得到 `float64`；画图不受影响。


### 1.3 pandas

#### `agg()`：一次算多个统计量


```python
train_set.groupby(mask)['SeriousDlqin2yrs'].agg(['count', 'mean'])
```

- **三种写法**：

| 写法                                                                               | 效果                                                 |
| ---------------------------------------------------------------------------------- | ---------------------------------------------------- |
| `agg('mean')`                                                                    | 单个函数，结果是一列                                 |
| `agg(['count', 'mean'])`                                                         | 多个函数，结果是**多级列名**（第一层是函数名） |
| `agg(样本数=('SeriousDlqin2yrs', 'count'), 违约率=('SeriousDlqin2yrs', 'mean'))` | 命名聚合，列名自己定，最适合直接写进报告             |

- **`size` 与 `count` 的分水岭**：

| 函数 | 数什么 | 遇到 `NaN` | 需要指定列吗 |
| --- | --- | --- | --- |
| `size` | 组内**行数** | 照数 | 不需要，它不关心是哪一列 |
| `count` | 组内**非缺失值个数** | 不数 | 需要 |

`groupby('bin')['y'].agg(n='size', bad='sum')` 这种写法里，`['y']` 是给 `sum` 用的——`sum` 必须知道加哪一列；`size` 顺便也能用，但它其实与列无关。标签列无缺失时两者结果相同，有缺失就分道扬镳：`y = [1.0, nan]` 一组，`size` 给 2，`count` 给 1。

- **命名聚合有两种位置**：

| 写法 | 作用的分组对象 | 说明 |
| --- | --- | --- |
| `groupby('bin')['y'].agg(n='size', bad='sum')` | 已选列的 SeriesGroupBy | 等号左边自定义输出列名，右边是**方法名字符串** |
| `groupby('bin').agg(n=('y', 'size'), bad=('y', 'sum'))` | 未选列的 DataFrameGroupBy | 元组第一项是列名、第二项是函数名 |

两者输出列名完全一样。第一种更短，代价是前面必须先 `['y']` 选列；第二种一行写完，但列名重复出现。

- **`agg` 里的字符串是方法名，不是列名**：`agg(n='size')` 的 `'size'` 指 `SeriesGroupBy.size`。想指定列得用字典形式或元组形式，写错会抛 `AttributeError`，不会静默取空。

- **字典形式**：`df.groupby('bin').agg({'y': 'sum', 'age': 'mean'})`，键是列名、值是函数；同一列要多个函数就传列表 `{'y': ['sum', 'mean']}`，列名会自动变成多级。

- **`agg` / `transform` / `apply` 的区别**：

| 方法          | 每组返回         | 结果形状       | 典型用途                       |
| ------------- | ---------------- | -------------- | ------------------------------ |
| `agg`       | 一个或几个标量   | 每组一行       | 汇总统计（均值、计数、违约率） |
| `transform` | 与组等长的一组值 | 与原始行数相同 | 组内标准化、把组均值贴回每一行 |
| `apply`     | 任意             | 任意           | 自定义复杂逻辑                 |

- **记忆点**：要"每组一行结论"用 `agg`；要"把组结论贴回每一行"用 `transform`。


#### `all()`：把布尔序列归约成「全都是吗」

```python
import pandas as pd

s = pd.Series([True, True, False])
s.all()       # False：不是所有元素都为 True
s.any()       # True：至少一个为 True
s.sum()       # 2：True 的个数
s.mean()      # 0.666...：True 的比例
```

| 写法 | 归并方向 | 返回 |
| --- | --- | --- |
| `s.all()` | 整个 Series | 单个 `True` / `False` |
| `df.all()` / `df.all(axis=0)` | 跨行 | 每**列**一个布尔 → Series |
| `df.all(axis=1)` | 跨列 | 每**行**一个布尔 → Series |
| `df.all().all()` | 整张表 | 单个 `True` / `False` |

| 参数 | 说明 |
| --- | --- |
| `axis` | `0` / `'index'` 跨行归并；`1` / `'columns'` 跨列归并；默认 `0` |
| `bool_only` | 为 `True` 时只考虑布尔列，非布尔列不参与 |
| `skipna` | 默认 `True`，缺失值不参与判断 |
| 返回 | Series → 标量；DataFrame → 默认逐列的 Series |

**本机实测**（Python 3.14.4 / pandas 3.0.6 / numpy 2.5.4）：

```python
import numpy as np

pd.Series([], dtype=bool).all()                       # True
pd.Series([True, np.nan]).all()                        # True
pd.Series([True, np.nan]).all(skipna=False)            # True
pd.DataFrame({'a': [True, True], 'b': [True, False]}).all()
# a     True
# b    False
# dtype: bool
```

| 坑 | 实测结果 | 怎么防 |
| --- | --- | --- |
| 空对象 | `pd.Series([], dtype=bool).all()` → `True` | 空集上「全都满足」算真，不会报错反而给出假的「全部通过」；先查 `.empty` |
| 含 NaN | `[True, NaN].all()` 与 `all(skipna=False)` 实测都 → `True` | 含缺失时先确认，别让缺失悄悄隐身 |
| DataFrame 想要单个布尔 | `df.all()` 返回的是 Series | 补一次 `.all()`，或先压成一维 Series |

`all()` 与 `any()` 是对偶：一个问「全都吗」，一个问「有没有」；`any()` 的轴方向表见本节 `any()` 条。

**记忆点**：`all()` 是归约——把一串布尔压成一个布尔；放进 `if` 之前必须有这一步（见 3.24）。

#### `any()`：沿某个轴归并，有一个 `True` 整组就是 `True`

```python
df.any()                # 等价于 axis=0：每一列是否有 True
df.any(axis=0)          # 竖着归并 → 长度 = 列数
df.any(axis=1)          # 横着归并 → 长度 = 行数
s.any()                 # Series 直接返回一个布尔
```

| 写法 | 归并方向 | 返回 |
| --- | --- | --- |
| `df.any()` / `df.any(axis=0)` | 竖着（跨行） | 每个**列**一个布尔 |
| `df.any(axis=1)` | 横着（跨列） | 每个**行**一个布尔 |
| `s.any()` | 整个 Series | 单个 `True` / `False` |

实测（3 行 × 3 列）：

```python
df = pd.DataFrame({'a': [0, 96, 0], 'b': [0, 98, 0], 'c': [0, 98, 7]})
df.isin([96, 98])

df.isin([96, 98]).any(axis=1)   # 0:False  1:True  2:True   ← 每行"有没有一个"
df.isin([96, 98]).any(axis=0)   # a:True  b:True  c:True    ← 每列"有没有一个"
```

**`any` 与 `all` 的分工**：

| 方法 | 含义 | 典型场景 |
| --- | --- | --- |
| `.any(axis=1)` | 只要有**一个**为真，整行为真 | 多列里"任意一列异常就标记这个人" |
| `.all(axis=1)` | **全部**为真，整行才为真 | 多列"必须同时异常"才算 |

**为什么常配 `isin` 一起用**：`isin` 出来的是**多列**布尔表，赋给一个列名会报 `ValueError: Wrong number of items passed 3, placement implies 1`；`any(axis=1)` 负责把多列压成一列。

**注意**：`any` 的默认轴是 **0**，不写 `axis` 拿到的是"每列"的结论，不是每行。

#### `astype()`：整列换 dtype

**一句话**：`astype(目标类型)` 返回**新的** Series 或 DataFrame，整列转换 dtype，原对象不动。

```python
s = pd.Series([1, 2, np.nan])
s.astype(float)        # 1.0  2.0  NaN
s.astype('Int64')      # 1  2  <NA>    可空整型，允许缺失
s.astype(str)          # '1.0'  '2.0'   缺失仍是缺失
s.astype('category')   # 转分类，取值可枚举时省内存
```

| 目标类型 | 结果 | 典型用途 |
| --- | --- | --- |
| `float` | `int → float64`，`NaN` 继续是 `NaN` | 后面要装缺失、要做浮点比较 |
| `'Int64'` | 可空整型，缺失显示为 `<NA>` | 整数列有缺失，又不想升成浮点 |
| `int` | 要求无缺失、无小数 | 确认干净后的最终类型 |
| `str` | pandas 3.x 的 `str` dtype | 拼标签、拼区间文字 |
| `'category'` | 分类 dtype，带 `cat.categories` | 取值可枚举、要省内存 |

**两个坑**：

| 坑 | 实测结果 |
| --- | --- |
| 有缺失还转 `int` | 抛 `pandas.errors.IntCastingNaNError: Cannot convert non-finite values (NA or inf) to integer`，提示里会建议改用 `'Int64'` |
| 有小数还转 `int` | 不报错，**向 0 截断**：`[1.9, -1.9]` → `[1, -1]` |

第二条更危险，因为没有任何提示，`2.7` 会安安静静变成 `2`。

**`astype(str)` 在 pandas 3.x 换了行为**：实测 `pd.Series([1.0, np.nan]).astype(str)` 的 dtype 是 `str`，缺失**仍然是缺失**（`isna()` 为 `[False, True]`），不会变成字符串 `'nan'`。pandas 2.x 下是 object dtype 且 `NaN` 会变成字面量 `'nan'`，做字符串拼接时要留意这个版本差异。

**为什么分箱前常写 `.astype(float)`**：`pd.cut(..., labels=False)` 返回的箱号列在含缺失时是 float，先统一成 float，后面 `b[mask] = 箱号` 才不会因为两边 dtype 不一致而出意外；对可空整型来说，`astype(float)` 这一步同时把 `pd.NA` 统一成 `np.nan`，后面的 `isna()` 与布尔切片才对得上。

**记忆点**：`astype` 永远返回新对象，想要原地得写 `df['c'] = df['c'].astype(...)`；转 `int` 之前先确认没有缺失，否则不是报错就是静默截断。


#### `clip()`：把越界值替换成边界值（上截断 / 下截断）

```python
import numpy as np
import pandas as pd

s = pd.Series(np.arange(1, 101, dtype=float))
q99 = s.quantile(0.99)          # 99.01
capped = s.clip(upper=q99)      # 大于 99.01 的 1 个值变成 99.01，其余不动
capped.max()                    # 99.01
```

- **参数与返回值**：

| 参数 | 含义 |
| --- | --- |
| `lower` / `upper` | 下界 / 上界；可给标量，也可给与列等长的序列 |
| `axis` | 边界按行还是按列对齐；单列 Series 不用给 |
| 返回值 | 同形状的新 Series / DataFrame，**原对象不改**；要落地必须显式赋值 |

- **等价写法**：`s.where(s <= q99, q99)`、`s.mask(s > q99, q99)`、`np.where(s > q99, q99, s)` 都能做上截断；它们与 `clip` 在「是否保留 NaN」「能否一次写上下界」上的差别，见 2.16 的选型表。

- **本机实测**（Python 3.14.4 / pandas 3.0.6 / numpy 2.5.4）：`np.arange(1, 101)` 的 `quantile(0.99)` = `99.01`，`clip(upper=99.01)` 后 `max()` = `99.01`，原 100 被替换 1 条；`pd.Series([np.nan, 200.0]).clip(upper=99.01)` 返回 `[nan, 99.01]`，NaN 原样保留。
- **注意**：`clip` 不动 NaN、也不报错；数据里若有 `inf`，先看 3.26——`quantile` 会先返回 `nan`，截断静默失效。
- **记忆点**：截断是「越界就按边界记账」，不是删行、不是置 NaN；想留痕迹就另起一列 flag。

#### `pd.concat()`：把多列统计拼成一张表


```python
pd.concat([pd.DataFrame(data[j].describe()) for j in data.columns], axis=1)
```

- 列表推导先给每一列造一个单列 DataFrame，`concat(axis=1)` 按列拼起来 —— 这是"多列描述统计合成一张表"的标准写法。
- 必须先用 `pd.DataFrame(...)` 包一层，否则 `concat` 拼不上 Series（会变成按行追加）。


#### `pd.crosstab()`：两个分类变量的交叉计数表

**作用**：行 = 变量 A 的取值，列 = 变量 B 的取值，格子 = 同时满足两者的行数。两个变量单独看都看不出关系，交叉之后「两个都满足」的格子才会暴露出来。

```python
import pandas as pd

df = pd.DataFrame({
    'A': ['x', 'x', 'y', 'y', 'y', 'y'],
    'B': [0, 1, 1, 0, 0, 1],
    'y': [1, 0, 1, 1, 0, 1],
})

tab = pd.crosstab(df['A'], df['B'])   # 默认：数人数
print(tab)
```

本机实测（pandas 3.0.6）：

```text
B  0  1
A      
x  1  1
y  2  2
```

**返回值**

| 项目 | 说明 |
| --- | --- |
| 类型 | `pandas.DataFrame`，不是 Series |
| `index` | 第一个变量的取值；`index.name` = 第一列名 |
| `columns` | 第二个变量的取值；`columns.name` = 第二列名 |
| 值 | 默认是计数（`int64`）；**空组合自动补 0** |
| 顺序 | 行 / 列按取值升序；布尔是 `False → True` |

**参数**

| 参数 | 默认 | 作用 | 常用取值 |
| --- | --- | --- | --- |
| `index` | 必填 | 行变量 | Series / 数组 |
| `columns` | 必填 | 列变量 | Series / 数组 |
| `values` | `None` | 填了就不再数人数，改为对 `values` 聚合 | 数值列 |
| `aggfunc` | `None`（等价 `count`） | 配合 `values` 使用 | `'mean'` / `'sum'` |
| `margins` | `False` | 加一行一列 `All`（边际合计） | `True` |
| `normalize` | `False` | 把人数转成比例 | `'all'` / `'index'` / `'columns'` |
| `dropna` | `True` | 丢掉「结果整列都是 `NaN`」的列，**不是丢空组合** | `False` 保留 |
| `rownames` / `colnames` | `None` | 给行 / 列索引命名 | 字符串 |

**`normalize` 三种口径（本参数的核心）**

| 取值 | 分母 | 格子的含义 | 合计 |
| --- | --- | --- | --- |
| `False`（默认） | 无 | 人数 | 全表 = 总样本量 |
| `'all'` | 总行数 | 联合概率 P(A 且 B) | 全表 = 1 |
| `'index'` | 每行的合计 | 条件概率 **P(B \| A)** | 每行各自 = 1 |
| `'columns'` | 每列的合计 | 条件概率 **P(A \| B)** | 每列各自 = 1 |

同一份 6 行数据的本机实测（pandas 3.0.6）：

```text
# normalize='index'        # normalize='columns'      # normalize='all'
B    0    1                B      0      1             B      0      1
A                          A                          A
x  0.5  0.5                x  0.333  0.333            x  0.167  0.167
y  0.5  0.5                y  0.667  0.667            y  0.333  0.333
```

- 换 `normalize` 不是「美化数字」，而是**换一个问题**：问「缺了 A 的人里有多少也缺 B」用 `'index'`，问反方向用 `'columns'`。
- 两个方向都要报，只报一个说不清「谁包含谁」。

**`margins=True`：拿边际合计**

```python
print(pd.crosstab(df['A'], df['B'], margins=True))
```

本机实测（pandas 3.0.6）：

```text
B    0  1  All
A             
x    1  1    2
y    2  2    4
All  3  3    6
```

边际合计是判断「独立 / 关联」的基准：若两变量独立，格子的期望人数 ≈（行合计 × 列合计）÷ 总数。卡方检验用的就是这个期望。

**`values` + `aggfunc`：格子不再是人头数**

```python
print(pd.crosstab(df['A'], df['B'], values=df['y'], aggfunc='mean').round(3))
```

本机实测（pandas 3.0.6）：

```text
B    0    1
A          
x  1.0  0.0
y  0.5  1.0
```

- 加了 `values`，表的性质就变了：格子里是 `y` 的均值，不再是人数；此时表里的小数**不能**再当频数喂给卡方。

**空组合默认补 0（不用 `dropna=False`）**

```python
a = pd.Series([True, True, False, False])
b = pd.Series([True, False, False, False])   # 没有「只缺 B」的行
print(pd.crosstab(a, b))
```

本机实测（pandas 3.0.6）：

```text
col_0  False  True
row_0             
False      2      0
True       1      1
```

- `(False, True)` 这一格是 0，默认就显示出来了。**`dropna` 管的是「整列全 NaN 的结果列」，不是空组合**。
- 如果连行 / 列标签都要固定顺序（比如必须是 `[True, False] × [1, 0]`），在 `crosstab` 之后接 `.reindex(index=[...], columns=[...], fill_value=0)`。

**与 `groupby` 的等价关系**

```python
df.groupby(['A', 'B']).size().unstack(fill_value=0)   # 等价写法
pd.crosstab(df['A'], df['B'])
```

- 要「数两维交叉」用 `crosstab`；要「分组后对某列做复杂计算」用 `groupby`。

**边界与注意**

| 情况 | 处理 |
| --- | --- |
| 连续变量直接传 | 会生成几千 × 几千的表，又慢又读不了；先分箱或转成布尔 |
| 输入 Series 索引有重复标签 | 报 `cannot reindex on an axis with duplicate labels`，先 `.to_numpy()` 或 `.reset_index(drop=True)`，见 3.21 |
| 想固定行列顺序 | `crosstab` 默认按取值升序，布尔为 `False → True`；需要别的顺序就 `.reindex(...)` |
| `NaN` 直接当输入 | 会被当成一个独立取值（多出一行 / 一列）；先想清楚它代表什么，或先 `isna()` 转布尔 |

> **一句话**：**`crosstab` = 两维人数盘点表；`margins` 给独立性判断的基准，`normalize` 换你要问的问题，空组合默认补 0。**

> 项目用法：缺失列嵌套检查见《Credits_EDA_EDA知识框架.md》1.4 的 5.3；缺失结构可视化见本文件 2.3；与卡方检验的配合见 1.4 scipy 的 `chi2_contingency()`。


#### `cut()`：按边界把连续值切成区间

```python
pd.cut(x, bins, right=True, labels=None, retbins=False,
       precision=3, include_lowest=False, duplicates='raise', ordered=True)
```

一句话：**把连续变量离散化**——你给几条边界，它把每个值归到对应的箱里，箱与箱之间**等宽或按你指定的宽度**。

**参数**：

| 参数 | 作用 | 常用取值 |
| --- | --- | --- |
| `x` | 待切分的**一维**数据 | Series / ndarray / list |
| `bins` | 边界，决定怎么切 | 整数（等宽）、边界序列、`IntervalIndex` |
| `right` | 区间开闭 | `True`→`(a, b]`；`False`→`[a, b)` |
| `labels` | 箱的标签 | `None`（返回区间）、列表（自定义）、`False`（返回整数码） |
| `retbins` | 是否顺带返回边界数组 | `True` 时返回 `(结果, 边界)` |
| `precision` | 区间标签保留几位小数 | 默认 3 |
| `include_lowest` | 是否把最左端点算进第一箱 | 默认 `False` |
| `duplicates` | 边界重复时怎么办 | `'raise'` 报错 / `'drop'` 去重 |

**`bins` 的四种形态**：

| 形态 | 例子 | 结果 |
| --- | --- | --- |
| 整数 k | `bins=5` | 等宽切 5 箱（边界自动向外扩 0.1% 以包住 min/max） |
| 自定义边界 | `bins=[0, 1, 5, 10]` | 3 个箱，**超出边界的值变 NaN** |
| 右端敞开 | `bins=[0, 1, 5, 10, np.inf]` | 最后一箱 `[10, inf)`，所有大的值归一箱 |
| 复用边界 | `bins=edges`（上次 `retbins=True` 拿到的） | 训练集与测试集用**同一套箱** |

**实测**：

```python
s = pd.Series([0, 0.5, 1, 3, 9, 15])

pd.cut(s, bins=[0, 1, 5, 10, np.inf], right=False)
# [0, 1) [0, 1) [1, 5) [1, 5) [5, 10) [10, inf)

pd.cut(s, bins=[0, 1, 5, 10, np.inf], right=False, labels=False)
# 0  0  1  1  2  3        ← 整数码，从 0 开始

pd.cut(s, bins=4)         # 等宽 4 箱，边界自动生成
```

**返回值长什么样**

| 输入 | 返回 | dtype |
| --- | --- | --- |
| `Series` | `Series` | `category` |
| `ndarray` / `list` | `Categorical` | `category` |
| `labels=False` | `ndarray` | `int64`（缺值编成 `-1`） |
| `labels=[...]` | 每格是标签字符串 | `category` |

打印出来是这样：

```text
0      [0.0, 1.0)
1      [0.0, 1.0)
2      [1.0, 5.0)
3      [5.0, 10.0)
4     [10.0, inf)
dtype: category
Categories (4, interval[float64, left]): [[0.0, 1.0), [1.0, 5.0), [5.0, 10.0), [10.0, inf)]
```

三处要点：

| 位置 | 含义 |
| --- | --- |
| `dtype: category` | 它不是数值列，是**分类列** |
| `Categories (4, interval[float64, left])` | 一共 4 个箱、区间是浮点型、`left` 表示左闭 |
| `[10.0, inf)` | 最后一箱右端敞开 |

**每个格子是 `pd.Interval` 对象**，不是字符串：

```python
b = pd.cut(s, bins=[0, 1, 5, 10, np.inf], right=False)
b[0].left      # 0.0
b[0].right     # 1.0
b[0].closed    # 'left'    ← 说明是 [0.0, 1.0)
b[4]           # Interval(10.0, inf, closed='left')
```

**转回数字的三种方式**：

```python
b.cat.codes                  # 0, 0, 1, 2, 3   ← 缺值编成 -1
b.astype(str)                # '[0.0, 1.0)' 这样的字符串
pd.cut(s, bins=..., labels=False)   # 直接给整数码，不走 category
```

**两个容易忽略的细节**：

| 细节 | 说明 |
| --- | --- |
| 没用到的箱仍留在 `Categories` 里 | `groupby` 时要写 `observed=True`，否则会出现空箱 |
| `value_counts()` 默认只统计出现过的箱 | 想保留全部箱看 `sort_index()` 后的结果 |

**`right` 决定 10 落在哪**：

| 写法 | 区间 | `10` 落点 |
| --- | --- | --- |
| `right=False` | `[a, b)` | 最后一箱 `[10, inf)` |
| `right=True`（默认） | `(a, b]` | 前一箱 `(5, 10]` |

**做成对照表方便看**：

```python
df_bin = pd.DataFrame({'值': s, '箱': pd.cut(s, bins=[0, 1, 5, 10, np.inf], right=False)})
```

**保留边界、复用给测试集**：

```python
_, edges = pd.cut(train, bins=[0, 1, 5, 10, np.inf], right=False, retbins=True)
bins_test = pd.cut(test, bins=edges, right=False)   # 同一套箱，不会因为测试集分布不同而变形
```

**三个注意**：

| 注意 | 说明 |
| --- | --- |
| 超出边界的值是 `NaN`，**不报错** | 想兜住则用 `-np.inf` / `np.inf` 封住两端 |
| 输入 `NaN` 输出也是 `NaN` | `cat.codes` 会把 `NaN` 编成 **-1**，不能当正常类别用 |
| `np.inf` 只能在首尾 | 中间放 `inf` 会切出无效区间 |

**和另外两个容易混的工具分工**：

| 工具 | 切法 | 每箱样本量 |
| --- | --- | --- |
| `pd.cut` | **等宽**（或按你指定边界） | 不一定相等 |
| `pd.qcut` | **等频**（按分位数） | 每箱尽量相等 |
| `np.digitize` | 返回箱的**下标**，不生成区间标签 | 由你给的边界决定 |

#### `Series.diff()`：pandas 的差分


这是最容易踩的坑。对比：

| 维度 | `s.diff()` | `np.diff(s)` |
| --- | --- | --- |
| 归属 | pandas 方法 | numpy 函数 |
| 返回类型 | `Series` | `ndarray` |
| 长度 | 与原 Series**相同**（n） | **n−1** |
| 首元素 | **`NaN`**（没有前一个可比） | 不存在 |
| 索引 | 保留 | 丢弃 |
| 语义 | 每个元素与前一个元素的差 | 每个**缝隙**的差 |

实测：

```text
s          = [0, 1, 1, 0, 0, 0, 1, 0]
s.diff()   = [nan, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0, -1.0]    长度 8
np.diff(s) = [1, 0, -1, 0, 0, 1, -1]                       长度 7
```

**为什么游程检验必须用 `np.diff`？**

`R = 1 + Σ|M_i − M_{i+1}|` 的求和是 `n−1` 项，正好对应 `n−1` 个缝隙。`Series.diff()` 返回 `n` 项，多出的那个 `NaN` 会造成实际后果：

```python
np.count_nonzero(s.diff())        # 5
1 + np.count_nonzero(s.diff())    # 6   ← 错！正确答案是 5
1 + np.count_nonzero(np.diff(s))  # 5   ← 对
```

原因：`np.count_nonzero` 判的是「≠ 0」，而 **`NaN` 不等于 0**，那个首元素 `NaN` 被当成一个断点数了进去（实测 `np.count_nonzero([np.nan, 1.0, 0.0]) == 2`）。**`R` 会凭空多 1。**

> 一句话：`Series.diff()` 是「每个人跟前面那个人比」，`np.diff()` 是「数队伍里相邻两人之间的缝」。游程要的是缝。


#### `drop()`：按索引删行


```python
train_set = train_set.drop(axis=0, index=bad_index)   # 按索引删行
```

- `axis=0` 删行、`axis=1` 删列；`index=` 接的是**行标签**，不是位置序号。


#### `dropna()`：按缺失删行或删列

**一句话**：返回删掉缺失后的**新对象**，默认口径是「任意一列有缺失就删掉整行」，是 pandas 里最狠的一个默认值。

```python
df.dropna()                    # 任一行有 NaN 就删这行（默认）
df.dropna(axis=1)              # 任一列有 NaN 就删这列
df.dropna(how='all')           # 整行全 NaN 才删
df.dropna(subset=['age'])      # 只看 age 这一列有没有缺失
df.dropna(thresh=3)            # 非缺失个数 >= 3 才保留
s.dropna()                     # Series 版：删掉 NaN 元素
```

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `axis` | 0 | 0 删行，1 删列 |
| `how` | `'any'` | `'any'` 有一个缺失就删，`'all'` 全缺才删 |
| `subset` | 无 | 只在这些列上看缺失 |
| `thresh` | 无 | 非缺失个数达到这个数才保留，与 `how` 互斥 |
| `inplace` | `False` | 是否原地改 |

实测 3 行数据 `{a: [1, nan, 3], b: [1, 2, nan]}`：

| 调用 | 剩余行数 |
| --- | --- |
| `df.dropna()` | 1 |
| `df.dropna(how='all')` | 3 |
| `df.dropna(subset=['a'])` | 2 |
| `df.dropna(thresh=1)` | 3 |
| `pd.Series([1, nan, 3]).dropna()` | 2（返回 `[1.0, 3.0]`） |

**分箱场景只对 Series 用，不动原表**。`pd.qcut(x.dropna(), ...)` 的目的只是「算分位点时别被 `NaN` 干扰」，后面 `pd.cut(x, ...)` 仍然要拿**含缺失的原列**去切，这样缺失才能被单独编成一箱。删行是给统计量清场，不是真的要丢掉这批人。

**与 `fillna()` 的分工**：

| 想要 | 用 |
| --- | --- |
| 这批人不要了，或缺失极少可以直接扔 | `dropna()` |
| 人要留着，缺失本身有信息 | `fillna()` 填一个值，或另开指示列 |
| 只想让某个统计量跳过缺失 | `x.dropna()` 传进函数，原表不动 |

**记忆点**：默认 `how='any'`，一列缺就删整行，最容易把样本删掉一大半；只想让计算跳过缺失，用 `x.dropna()` 而不是 `df.dropna()`。默认口径引发的具体事故见 3.16。


#### `duplicated()` 与 `drop_duplicates()`：查重与去重


```python
check_repeat = train_set[train_set.duplicated()]     # 重复行（除第一条外的那些）
train_set = train_set.drop_duplicates(ignore_index=True)
```

- `duplicated()`：第一次出现的记为 `False`，之后重复的记为 `True`，返回与行数等长的布尔 Series，配合中括号就是"筛出重复行"。
- `drop_duplicates(ignore_index=True)`：删掉重复行；`ignore_index=True` 顺便把索引重置成 `0..n-1`。
- 不重置索引的话，后面 `np.where(...)[0]` 取到的位置和索引会对不上。


#### `eq()`：逐元素比较，产出同形状布尔掩码

```python
import pandas as pd

s = pd.Series([1, 2, 1])
s.eq(1)       # 0:True  1:False  2:True
(s == 1)      # 与上式完全相同
s.ne(1)       # 相反：逐元素判断是否 != 1
```

pandas 的比较方法族，`eq` 只是其中一员：

| 方法 | 运算符 | 方法 | 运算符 |
| --- | --- | --- | --- |
| `eq` | `==` | `lt` | `<` |
| `ne` | `!=` | `le` | `<=` |
| `gt` | `>` | `ge` | `>=` |

| 项 | 说明 |
| --- | --- |
| 参数 `other` | 标量、Series 或 DataFrame |
| 参数 `axis` | 与 `other` 对齐的方向：`0` 按行索引、`1` 按列名 |
| 返回 | 与调用对象**同形状**的布尔对象（布尔掩码） |
| NaN | `NaN` 与任何值（包括自己）比较都是 `False` |

**本机实测**（Python 3.14.4 / pandas 3.0.6 / numpy 2.5.4）：

```python
s = [1, 2, 1]
s.eq(1)           # [True, False, True]
(s == 1)          # [True, False, True]
s.eq(1).all()     # False
s.eq(1).any()     # True
s.eq(1).sum()     # 2
```

**为什么用方法而不是 `==`**：

| 场景 | 方法形式的优势 |
| --- | --- |
| 方法链 | `s.nunique().eq(1).all()` 一气呵成；`==` 要加括号 `(s.nunique() == 1).all()` |
| 对齐比较 | `df.eq(other, axis=0)` 能指定按行索引还是按列名对齐 |
| 当函数传 | 可写进 `pipe` / `apply`，例如 `df.pipe(pd.DataFrame.eq, 1)` |

两者结果完全相同，选哪个取决于可读性。

**记忆点**：`eq()` 是「逐个比」，产出掩码；`all()` 是「全都吗」，把掩码压成一个布尔。`nunique(axis=1).eq(1).all()` 这串就是两者配合的典型用法（见 2.13）。

#### `groupby()`：拆分—应用—合并


```python
train_set.groupby(mask)[['age', 'DebtRatio']].median()
```

- **三步机制**：
  1. **拆分（split）**：按分组键把行分成若干组；
  2. **应用（apply）**：对每组做同一个计算（`median()` / `mean()` / `describe()`）；
  3. **合并（combine）**：把每组结果拼回一张表，**分组键自动变成结果的行索引**。
- **分组键可以是**：列名（`'SeriousDlqin2yrs'`）、布尔 Series（`mask`）、与行对齐的数组或 Series（如 `bin_id`）。要求长度一致、**按 index 对齐**，不是按位置硬塞。
- **选列**：`groupby(...)[['col1', 'col2']]` 只对指定列计算；`groupby(...)['col']` 得到 Series。
- **两个坑**：
  - 分组键含 `NaN` 时默认**丢弃**该组，要保留就加 `dropna=False`；
  - 分组键是 `Categorical`（如 `pd.cut` 的结果）时，建议加 `observed=True`，否则会为没出现的类别生成空组。
- **它只负责「排队」，不算数**：`groupby` 单独出现时不产生任何结果，只是记下「以后按这个键分组」。真正的计算发生在后面接的聚合方法上：

```python
g1 = df.groupby('bin')        # 分组对象，还没算出任何东西
g2 = df.groupby('bin').size() # 到这里才有结果
```

在 notebook 里只跑到 `.groupby('bin')` 就回车，看到一个对象而不是表，就是这个原因。

- **常用聚合方法**（接在 `groupby` 后面）：

| 方法 | 每组返回 | 典型用途 |
| --- | --- | --- |
| `size()` | 行数 | 每箱多少人 |
| `count()` | 非缺失个数 | 每箱多少个有效值 |
| `sum()` | 求和 | 0/1 标签求和 = 坏人数 |
| `mean()` | 均值 | 违约率 |
| `median()` / `quantile()` | 分位数 | 分布对比 |
| `nunique()` | 去重个数 | 每箱几个不同取值 |
| `agg()` | 任意几个标量 | 一次要多个统计量 |
| `transform()` | 与组等长 | 把组结论贴回每一行 |
| `filter()` | 整组保留或丢弃 | 按组条件筛行 |

- **`sort` 参数**：默认 `True`，结果按分组键升序；写 `sort=False` 则按「首次出现顺序」排列。画 WOE 图时升序正好是横轴顺序，不用额外排。

- **空箱不会出现**：`groupby` 只输出数据里**真出现过**的分组，没人的箱不会补一行。所以 `len(g)` 天然等于「实际箱数」，与代码里声明的箱数（如 `prm=10`）可能不等。

- **`as_index=False`**：分组键默认变成结果的行索引；加这个参数后它退回成一列普通数据，适合之后要 `merge` 或直接写进报表的场合。

- **结果索引的 dtype 跟着分组键走**：箱号列若写成 `float64`（例如前面 `astype(float)` 过），结果索引就是 `float64`，画图刻度显示 `0.0`、`1.0`。想要整数刻度就在画图前 `astype(int)`。

- **本质**：SQL 里 `GROUP BY` 的 pandas 版本，也是"分箱统计"的通用工具。


#### `isin()`：逐格判断“属不属于这个集合”

```python
s.isin([96, 98])            # 每格问：你是 96 或 98 吗
df[cols].isin([96, 98])     # 逐格判断，返回同形状的布尔表
```

- 返回**与输入同形状**的布尔对象：Series 进、Series 出；DataFrame 进、DataFrame 出。
- 等价于 `(x == 96) | (x == 98)`，但传一个列表更短，值多了也不用一路 `|`。

实测：

```python
s = pd.Series([0, 96, 98, 5])
s.isin([96, 98])        # [False, True, True, False]
s.isin([96, 98]).sum()  # 2   ← 布尔求和 = 计数
```

**三个要点**：

| 要点 | 说明 |
| --- | --- |
| 值是**精确匹配** | `'96'`（字符串）不会命中 `96`（整数），dtype 不一致会静默返回全 `False` |
| `NaN` 返回 `False` | 不报错，适合先算再处理 |
| 集合可以是 Series / ndarray / set | 不必是 list |

**常见组合**：`isin(...).sum()` 数个数、`isin(...).any(axis=1)` 做行级标记、`isin(...).astype(int)` 做 0/1 编码。

#### `isnull()` + `sum()`：数每列缺了多少


```python
train_set['MonthlyIncome'].isnull().sum()      # 这一列缺了多少个
train_set.isnull().sum()                        # 每列缺了多少个（返回 Series）
```

- `isnull()` 返回同形状的布尔表，`sum()` 把 `True` 当 1 累加 —— **布尔 + sum = 计数**，这是 pandas 里数数的通用套路。


#### `iterrows()`：逐行遍历，每行交出一个 Series

最小可运行：

```python
import pandas as pd

df = pd.DataFrame({'变量': ['age', 'DebtRatio'], 'AUC': [0.6354, 0.5227]})

for i, r in df.iterrows():
    print(i, r['变量'], round(r['AUC'], 3))
# 0 age 0.635
# 1 DebtRatio 0.523
```

参数与返回值：

| 项 | 说明 |
| --- | --- |
| `i` | **原表的行索引**，不是 0、1、2 这样的计数器；原表索引打乱过就跟着乱 |
| `r` | 一行一个 Series，索引是列名，所以 `r['变量']` 能取值 |
| 返回 | 生成器，逐行吐 `(index, Series)`，不一次性占内存 |
| 改 `r` | 改的是**副本**，原表不动；要改原表走 `df.loc[i, 列名] = 值` |
| 空表 | 循环 0 次，不报错 |

本机实测（Python 3.14.4 / pandas 3.0.6 / numpy 2.5.4）：

| 表 | `r.dtype` | `r['a']` 的类型与值 |
| --- | --- | --- |
| `{'a': [1, 2], 'b': [3, 4]}`（全整数） | `int64` | `int64`，`1` |
| `{'a': [1, 2], 'b': [1.5, 2.5]}`（整数 + 浮点） | `float64` | **`float64`，`1.0`**（整数列被抬成浮点） |
| `{'a': [1, 2], 'c': ['x', 'y']}`（整数 + 字符串） | `object` | `int`，`1`（各自保持原类型） |

三行都来自 `r.to_dict()`，可见「整行统一 dtype」只在全数值时发生：表里只要混进一列浮点，整数列在行内就成了浮点。

速度（30000 行求和）：

| 写法 | 耗时 | 相对 |
| --- | --- | --- |
| `iterrows()` | 0.5949 秒 | 1× |
| `itertuples()` | 0.0092 秒 | 约 65× 快 |
| `df['a'].sum()`（向量化） | 0.00027 秒 | 约 2200× 快 |

四个要点：

| 要点 | 说明 |
| --- | --- |
| 只适合几十行的场景 | 每行都新建一个 Series，固定开销大；上万行的循环基本都要换写法 |
| 不要把 `r` 当原表的窗口 | `r` 是拷贝，`r['AUC'] = 0` 不报错也不生效，静默失效最坑 |
| 不要在循环里 `concat` | 逐行拼 DataFrame 是平方级开销，先在列表里攒 dict，出了循环一次建表 |
| 遍历期间不要改原表 | 后续行会读到改过的值，结果依赖循环顺序，不可复现 |

选型：

| 需求 | 用哪个 |
| --- | --- |
| 逐行打印、拼字符串、写日志 | `iterrows()`，可读性最好 |
| 逐行算数、行数上万 | `itertuples()`，namedtuple 比 Series 快一个量级，字段名按属性取 |
| 整列运算、条件打标 | 向量化；实在要按行就 `apply(axis=1)` |

```python
for row in df.itertuples():              # 字段按属性取：row.变量
    print(row.Index, row.变量, row.AUC)

for row in df.itertuples(index=False, name=None):   # 退化成普通元组，按下标取
    print(row[0], row[1])
```

记忆点：**`iterrows` 一行一个 Series，索引是原表索引，改它不改原表；表里混了浮点就把整数列抬成浮点，行数上万就换 `itertuples`。**


#### `map()`：逐元素套一条映射规则

最小可运行：

```python
import pandas as pd

s = pd.Series([0.0, 0.49, 0.5, 2.56, 5.0, 19.56, 20.0], index=list('ABCDEFG'))

def tag(v):                     # 四条阈值从上往下短路，第一个命中就返回
    if v < 0.5:
        return '高'
    if v < 5:
        return '中'
    if v < 20:
        return '偏低'
    return '低'

s.map(tag)                              # 函数映射：逐元素调用
s.map({1: '差', 2: '中', 3: '优'})       # 字典映射：按键查表
s.map(pd.Series({0.0: '高', 0.5: '中'}))  # Series 映射：拿本列的值去目标 Series 的索引里查
```

参数与返回值：

| 项 | 说明 |
| --- | --- |
| `arg` | 三种形态：函数 / dict / Series；给什么就按什么规则查 |
| `na_action` | 默认 `None`（NaN 也交给 `arg`）；`'ignore'` 时 NaN 原样跳过，不出现在结果里 |
| 返回 | **新** Series，长度与索引和原列一致；原列一个值都不改 |
| 索引用谁 | 结果用**原列**的索引；dict / Series 只借它们的键，不借索引顺序 |

本机实测（Python 3.14.4 / pandas 3.0.6）：

| 调用 | 输出 |
| --- | --- |
| `s.map(tag).tolist()` | `['高', '高', '中', '中', '偏低', '偏低', '低']` |
| `s.tolist()`（映射之后） | `[0.0, 0.49, 0.5, 2.56, 5.0, 19.56, 20.0]`，原列未改 |
| `(s.map(tag) == s.apply(tag)).all()` | `True` |
| `pd.cut(s, [0, 0.5, 5, 20, np.inf], labels=['高','中','偏低','低'], right=False)` | 与 `map(tag)` 逐元素相同 |
| `pd.Series([1, 2, 3, 5, None]).map({1:'差', 2:'中', 3:'优'}).tolist()` | `['差', '中', '优', nan, nan]` |
| `s.map(tag())` | `TypeError: tag() missing 1 required positional argument: 'v'` |
| `pd.Series([np.nan, 1.0]).map(tag).tolist()` | `['低', '中']`，NaN 四个 `if` 全不成立，落到末支 |
| `pd.Series([np.nan, 1.0]).map(tag, na_action='ignore').tolist()` | `[nan, '中']` |
| `type(s.map(tag))` | `pandas.Series` |

四个要点：

| 要点 | 说明 |
| --- | --- |
| 传对象，不传调用 | `map(tag)` 交出去的是函数本身；`map(tag())` 会先执行 `tag()`，当场 `TypeError`。加括号 = 现在调用，不加 = 把函数交出去 |
| 顺序即语义 | `if` 自上而下短路，第一个成立就 `return`；四个条件都不写下限，靠「前面都没中」保证不重叠，调换顺序会静默出错 |
| 边界左闭右开 | `<` 不含等号：`0.5` 归「中」、`5.0` 归「偏低」、`20.0` 归「低」；要含等号得写 `<=` |
| dict 缺键得 NaN | `na_action='ignore'` 只跳过输入端的 NaN，不处理查不到键的情况：`5` 与 `None` 都是 `nan` |

选型：

| 需求 | 用哪个 |
| --- | --- |
| 一条 if-else 分档 | `map(函数)`；想向量化就用 `pd.cut`（边界开闭见 `cut()` 节） |
| 一一对应查表（编码、改标签） | `map(dict)`；查不到要当默认值，先 `fillna` |
| 多条件组合 | `np.select`（见 2.16） |
| 要拿到整行 / 多列一起判断 | `apply(函数, axis=1)`；`map` 只按元素，拿不到邻居列 |

记忆点：**`map` 是「一个元素进、一个值出」的查表器；不加括号才是把函数交出去，加了括号是让它当场干活。**


#### `mean()` 用在布尔 Series 上：得到的是比例


```python
mask.mean()                     # 缺失比例 = True 的个数 / 总行数
mask.groupby(bin_id).mean()     # 每一段的缺失率
```

- **机制**：`True` 参与计算时当 1、`False` 当 0，所以**布尔序列的均值 = True 占比**；`.sum()` 则是 True 的个数。
- **和数值列的均值区分**：数值列 `.mean()` 是算术平均，会被极端值拉偏；缺失率只有 0/1，不存在这个问题。
- **常用写法**：`df[col].isna().mean()` 一行得到缺失率，比 `isna().sum() / len(df)` 更简洁。


#### `merge()`：按共同键把两张表横向拼起来

最小可运行：

```python
import pandas as pd

auc_ci = pd.DataFrame({'变量': ['age', 'DebtRatio'], 'auc_eff': [0.6354, 0.5227]})
iv = pd.DataFrame({'变量': ['age', 'DebtRatio', 'x'], 'IV': [0.2423, 0.0779, 0.5]})

auc_ci.merge(iv, on='变量', how='left')
#         变量  auc_eff      IV
# 0       age   0.6354  0.2423
# 1  DebtRatio   0.5227  0.0779
```

`on` 是钥匙，`how` 决定留谁：

| `how` | 保留哪些行 | 用在什么场合 |
| --- | --- | --- |
| `'left'`（默认） | 左表全部行，右表对不上补 `NaN` | 以左表为基准拼补充列，最常用 |
| `'inner'` | 两边都有的键 | 只要交集，会静默丢行 |
| `'outer'` | 两边全部键，对不上互相补 `NaN` | 核对两表变量集合是否一致 |
| `'right'` | 右表全部行 | 少用，等价于把两表换个位置写 `left` |
| `'cross'` | 笛卡尔积，不用键 | 造全组合 |

参数：

| 参数 | 说明 |
| --- | --- |
| `on` | 两表同名的键；不写时自动找同名公共列，容易被误猜 |
| `left_on` / `right_on` | 键名不同时分别指定；拼完两列都留在结果里 |
| `how` | 见上表 |
| `suffixes` | 重名列的后缀，默认 `('_x', '_y')` |
| `validate` | `'one_to_one'` / `'one_to_many'` / `'many_to_one'` / `'many_to_many'`，键不满足就抛 `MergeError` |
| `indicator` | 加一列 `_merge`，标 `both` / `left_only` / `right_only`，查漏用 |

本机实测（pandas 3.0.6），左表键 `a` / `b` / `c`，右表键 `a` / `c` / `d`：

| 场景 | 结果 |
| --- | --- |
| `how='left'` | 行数 3；`b` 的 IV 是 `NaN` |
| `how='inner'` | 行数 2；`b` 与 `d` 都消失 |
| `how='outer'` | 行数 4；`b` 的 IV 与 `d` 的 auc 都是 `NaN` |
| 右表键重复（`a` 出现两次） | 左表 `a` 那行变两行，**行数 3 → 4，不报错** |
| 同上加 `validate='one_to_one'` | 当场抛 `MergeError`，提示 `Merge keys are not unique in right dataset`，不会静默膨胀 |
| 两表都有 `v` 列 | 变成 `v_x` / `v_y`；传 `suffixes=('_auc', '_iv')` 得到 `v_auc` / `v_iv` |
| `left_on='变量'` + `right_on='col'` | 结果里 `变量` 与 `col` 两列并存，`col` 对不上的行是 `NaN` |
| 键里有 `NaN` | `NaN` 能与 `NaN` 匹配上（pandas 把缺失当同值处理），不像 SQL 那样永远不匹配 |

五个坑：

| 坑 | 现象 | 正确做法 |
| --- | --- | --- |
| 键不唯一 → 行数膨胀 | 一对多把左表行复制，不报警；之后算均值、求和都被重复计数 | 加 `validate='one_to_one'`，或拼前 `drop_duplicates(键)` |
| `how='inner'` 静默丢行 | 右表缺一个键，左表那行整体消失，下游「少一行」才发现 | 拼完立刻核对 `len(结果) == len(左表)`，或改用 `left` + `indicator` |
| 键 dtype 不一致 | 字符串 `'96'` 与整数 `96` 拼不上，右列全 `NaN` | 拼前统一 `astype`，或先比较两边 `dtype` |
| 忘记先切列 | 右表用不上的列也带进来，重名列被加后缀，还得手工改名 | 拼前写 `右表[['键', '需要的列']]` |
| 拼完索引不整齐 | 结果沿用左表索引，出现 `0, 4, 9, 2` 这类乱号 | 需要连续编号时接 `.reset_index(drop=True)` |

记忆点：**`merge` 是按键查表；`how` 决定留谁，`validate` 决定键重复时炸不炸，拼完先数行数对不对得上左表。**


#### `nunique()`：唯一值个数


##### `data[i].nunique() > 20` 在问什么

- `nunique()` = number of unique，**唯一值个数**；默认 `dropna=True`，**缺失值不算一个类别**。
- 实测（训练集 149,391 行）：

| 列                     | `nunique()`（默认） | `nunique(dropna=False)` | 差异                |
| ---------------------- | --------------------- | ------------------------- | ------------------- |
| `MonthlyIncome`      | 13,594                | 13,595                    | 多出的 1 个就是 NaN |
| `NumberOfDependents` | 13                    | 14                        | 同上                |

  `dropna=False` 会把"缺失"当成第 14 个取值；本函数只处理有缺失的列，用默认值即可，避免把 NaN 误当成真实类别。

- 阈值 20 是**经验分界**，不是数学规则：把"0–20 个取值的计数/类别变量"视作离散，把"取值成百上千的连续量"视作连续。
- `and` 是**短路求值**：第一项为 `False` 时不会执行 `nunique()`，非数值列直接落到 `else`。

##### 一句话记忆

`np.issubdtype(a, b)` = "a 是不是 b 这类"；`nunique()` = "这列有多少种取值（默认不算缺失）"。两个条件用 `and` 串起来，就是"**是数字、且取值够多，才当连续变量**"。


#### `plot.bar()`：把已经统计好的数据画成柱状图


**一句话**：`plot.bar` 是 pandas 挂在 `Series` / `DataFrame` 上的绘图方法，内部调一次 `Axes.bar`；**索引当 x 轴类别，值当柱子高度**。它只负责"摆柱子"，不负责数数。

**签名（常用部分）**

```python
Series.plot.bar(ax=None, figsize=None, color=None, width=0.5, rot=90,
                logy=False, use_index=True, stacked=False,
                ylim=None, title=None, xlabel=None, ylabel=None, **kwargs)
DataFrame.plot.bar(x=None, y=None, **kwargs)   # x 指定类别列，y 指定要画的数值列
```

**最小可运行代码**

```python
import pandas as pd
import matplotlib.pyplot as plt

counts = pd.Series([2, 3, 0], index=['(0,2]', '(2,10]', '(10,20]'])
ax = counts.plot.bar(figsize=(8, 3), color='#1f77b4', width=0.8, rot=45)
ax.bar_label(ax.containers[0], padding=2)   # 柱顶标数字，小箱的柱子看不见但数字看得见
plt.show()
```

**参数与实测默认值**（pandas 3.0.6 / matplotlib 3.11.2）

| 参数 | 默认 | 作用 | 本机实测 |
| --- | --- | --- | --- |
| `ax` | `None` | 画到指定子图 | 传入的 ax 原样返回（`out is ax` → `True`） |
| `figsize` | `None` → `(6.4, 4.8)` | 图尺寸 | 不传 ax 时按它建图；**传了 ax 也会改整张 figure 的尺寸** |
| `color` | `None` → 默认 `C0` | 柱色；传列表可逐柱上色 | `['#d62728','#1f77b4','#2ca02c']` → 三根柱三色 |
| `width` | `0.5` | 柱宽（0~1） | 默认实测 0.5 |
| `rot` | `90` | x 刻度旋转 | 默认 90（竖排）；要横排写 `rot=0` |
| `logy` | `False` | 纵轴取对数 | `True` 时 `ax.get_yscale() == 'log'` |
| `use_index` | `True` | 用索引当刻度；`False` 用 `0..n-1` | `False` 时刻度变成 `'0','1','2'` |
| `stacked` | `False` | 堆叠，**只对 DataFrame 生效** | Series 传 `True` 既不报错也不堆叠 |
| `ylim` / `title` / `xlabel` / `ylabel` | `None` | 轴范围与文字 | 四个都能直接写在参数里 |
| `legend` | 自动 | 图例 | Series 单组默认不显示图例 |

**返回值**：`matplotlib.axes.Axes`，所以画完还能接着改（`bar_label` / `set_yscale` / `tick_params`）。

**柱顶标数字**

```python
ax.bar_label(ax.containers[0], fmt='{:,.0f}', padding=2, fontsize=8)          # 统一格式
ax.bar_label(ax.containers[0], labels=['10', '2', '0'], padding=2)           # 每一根单独写
```

实测：默认 `fmt='%g'` → `'2','3','0'`；`fmt='{:,.0f}'` → `'146,052','2,967'`。`labels=` 传列表时长度要与柱数一致。

**三种输入对照**

| 输入 | 写法 | 画出来 |
| --- | --- | --- |
| 已统计频数（Series） | `counts.plot.bar()` | 索引 = 类别，值 = 柱高 |
| 表（DataFrame） | `df.plot.bar()`、`df.plot.bar(x='区间', y='count')` | 每列一组柱，自动图例 |
| 纯 matplotlib | `ax.bar(x, height)` | x 位置自己给，逐柱颜色最灵活 |

**四个注意**

1. **它不吃原始观测，也不吃 `pd.cut` 的结果**：category dtype 直接 `.plot.bar()` 报 `TypeError: no numeric data to plot`，中间必须过 `value_counts()`（见 3.19）。
2. **`ax=` 与 `figsize=` 别同时给**：实测双子图原 `figsize=(10,4)`，给 `ax` 又传 `figsize=(20,8)` 后整张图变成 `20×8`，别的子图一起被缩放。
3. **连续两次不传 `ax` 会画在同一张图上**：实测两次 `s.plot.bar()` 落在同一个 `Axes`，`ax.containers` 累积到 2 组；此时 `containers[0]` 是**第一次**那组，`bar_label` 会标到旧柱子上。
4. **顺序由索引决定**：索引没排序，柱子就按原顺序排（实测刻度就是原索引顺序），所以分箱频数先 `sort_index()`。

**一句话记忆**：`plot.bar` 是"索引当类别、值当高度"的画笔；**数数交给 `value_counts`，排序交给 `sort_index`，标注交给 `bar_label`**。


#### `qcut()`：按分位点等频切箱

**一句话**：`pd.qcut(x, q)` 按**分位点**切，每箱人数尽量相等；`pd.cut` 按**数值间距**切，每箱宽度相等。

```python
pd.qcut(s, 10)                              # 十分位，10 箱
pd.qcut(s, [0, .5, .8, 1])                  # 自定义分位点：0~50% / 50%~80% / 80%~100%
pd.qcut(s, 10, labels=False)                # 返回整数箱号 0..9
_, edges = pd.qcut(s, 10, retbins=True)     # 只要边界数组
```

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `q` | 必填 | 箱数（整数），或 0~1 之间的分位点列表 |
| `labels` | `None` | `None` 给区间标签，`False` 给整数箱号 |
| `retbins` | `False` | `True` 时额外返回边界数组 |
| `duplicates` | `'raise'` | 分位点撞车时：`'raise'` 报错，`'drop'` 丢掉重复点 |
| `right` | `True` | 区间开闭，`True` 是左开右闭 |

**返回值随 `retbins` 变**：

| `retbins` | 返回 |
| --- | --- |
| `False` | 一个 `Categorical`（`labels=False` 时是箱号 Series） |
| `True` | `(分组结果, 边界数组)` 二元组，边界是 `ndarray` |

所以提取边界要写成 `_, edges = pd.qcut(..., retbins=True)`，第一个返回值用 `_` 接住丢掉。

**`duplicates='drop'` 是静默降级**：要 10 箱，但数据里有大量重复值（大量 0、离散取值、极端偏态）时，分位点会撞车，实际箱数少于 10 且**不报错**。`q=10` 是上限，不是承诺，真实箱数要自己数 `len(edges) - 1`。实测 `[1,1,1,1,2]` 要 10 箱，只得到 4 个边界 = 3 箱。

**第一箱的左端点会被微调**：实测 `pd.qcut([1,2,3,4,5], [0,.5,.8,1])` 的三箱是 `(0.999, 3.0]`、`(3.0, 4.2]`、`(4.2, 5.0]`，左端点取 `0.999` 而不是 `1.0`，这样最小值才落得进去。这是 `qcut` 内部开了 `include_lowest` 的效果，不必自己再调。

**先收缩样本再算分位**：想让 0 单独成箱，就先把 0 摘掉算分位，再拿**原列**去切：

```python
_, edges = pd.qcut(x[x > 0], 10, duplicates='drop', retbins=True)   # 分位点只按正值算
edges[-1] = np.inf                                                  # 兜住最大值
b = pd.cut(x, bins=edges, right=False, labels=False)                # 原列照切，0 与 NaN 落空变 NaN
b[x == 0] = 0                                                       # 再手动指定 0 号箱
```

顺序不能反：`qcut` 只负责「算边界」，真正给每行编号的是 `cut`。这样 0 和缺失都能各自拿到独立箱号，而不必挤进第一位。

**与 `cut()` 的分工**：

| | `pd.cut` | `pd.qcut` |
| --- | --- | --- |
| 切法 | 等宽 / 按指定边界 | 等频 / 按分位点 |
| 每箱人数 | 不一定相等 | 尽量相等 |
| 边界来源 | 人定 | 数据算出来的 |
| 适合 | 口径固定、要跨期可比 | 探索分布、先看形状 |
| 稳定性 | 边界不变 | **每次换数据边界都变** |

最后一行是选型关键：`qcut` 的边界依赖当批数据，训练集与测试集各自 `qcut` 会切出两套不同的箱；要跨期可比，就得把 `edges` 存下来，两边共用同一套。

**记忆点**：`q` 是「想要的箱数」，加了 `duplicates='drop'` 之后就只是上限；边界要复用就先 `retbins=True` 取出来存好，别每次都重算。


#### `quantile()` 与 `describe()`：分位数与描述统计


```python
data[i].describe()            # count / mean / std / min / 25% / 50% / 75% / max
data[i].quantile(0.25)        # 单个分位数
data[i].quantile([0.01, 0.99])  # 一次要多个分位数
```

- `describe()` 只给固定的几个点，尾部会被压缩；要看尾部必须自己写 `quantile([0.001, 0.999, 1.0])`。
- 分位数是在**非缺失**值上算的，所以 `count` 会小于总行数。


#### `pd.read_csv()`：读入数据与 `index_col`


```python
train_set = pd.read_csv('data/GiveMeSomeCredit/cs-training.csv', index_col=0)
```

- `index_col=0`：把 CSV 的**第一列当行索引**（这里是行号），否则 pandas 会自动补一个 `0..n-1` 的索引。
- 不写 `index_col` 时，原表里那列"行号"会变成普通数据列，后面所有"按位置取"的分析都要多绕一步。


#### `rename()`：按映射改行名 / 列名，数据不动

```python
import pandas as pd

df = pd.DataFrame({'a': [1, 2], 'b': [3, 4]}, index=['r1', 'r2'])

df.rename(columns={'a': 'A'})     # 只改列名：按字典挑着改
df.rename(index={'r1': 'R1'})     # 只改行索引标签
df.rename(str.upper, axis=1)      # 传函数时批量作用到每个标签
df.rename({'a': 'A'}, axis=1)     # mapper + axis，与 columns= 等价
```

| 参数 | 作用 | 默认 |
| --- | --- | --- |
| `mapper` | 字典或函数：旧名 → 新名 | 无 |
| `index` / `columns` | 分别只改行 / 只改列，等价于 `mapper` 配 `axis` | `None` |
| `axis` | 配 `mapper` 用：`0` / `'index'` 改行、`1` / `'columns'` 改列 | `0` |
| `level` | MultiIndex 时只改指定层 | `None` |
| `errors` | 映射键不存在时：`'ignore'` 静默跳过、`'raise'` 报错 | `'ignore'` |
| `inplace` | 是否原地修改 | `False` |
| 返回 | **新对象**；`inplace=True` 时返回 `None` | — |

**本机实测**（Python 3.14.4 / pandas 3.0.6）：

```python
df = pd.DataFrame({'a': [1, 2], 'b': [3, 4]}, index=['r1', 'r2'])

df.rename(columns={'a': 'A'}).columns.tolist()     # ['A', 'b']
df.columns.tolist()                                 # ['a', 'b']：默认返回新对象，原表没动
df.rename(index={'r1': 'R1'}).index.tolist()       # ['R1', 'r2']
df.rename(str.upper, axis=1).columns.tolist()      # ['A', 'B']
df.rename({'a': 'A'}, axis=1).columns.tolist()     # ['A', 'b']
df.rename({'a': 'A'}).columns.tolist()             # ['a', 'b']：位置参数落在 axis=0，改的是行
df.rename(columns={'nope': 'X'}).columns.tolist()  # ['a', 'b']：errors 默认静默跳过
df.rename(columns={'nope': 'X'}, errors='raise')   # KeyError: "['nope'] not found in axis"

s = pd.Series([1, 2], name='old')
s.rename('new').name                 # 'new'：标量改的是 Series 自己的名字
s.rename({0: 'x'}).index.tolist()    # ['x', 1]：字典改的是索引标签

mi = pd.MultiIndex.from_tuples([('A', 1), ('A', 2), ('B', 1)], names=['g', 'n'])
df2 = pd.DataFrame({'v': [1, 2, 3]}, index=mi)
df2.rename(index={'A': 'a'}, level=0).index.tolist()
# [('a', 1), ('a', 2), ('B', 1)]：只改第 0 层
```

**与其他改名方式的分工**：

| 需求 | 用谁 | 为什么 |
| --- | --- | --- |
| 只改其中几个名字 | `rename()` | 按映射挑着改，没提到的保持原样 |
| 整条轴换成一组新名字 | `set_axis()` 或直接 `df.columns = [...]` | 要给全量且数量一致，`rename` 做不到批量对齐 |
| 给所有名字加统一前后缀 | `add_prefix()` / `add_suffix()` | 不必手写字典 |
| 改「轴的名字」而不是标签 | `rename_axis()` | `rename` 改的是标签值，不是 `index.name` / `columns.name` |

| 坑 | 实测表现 | 怎么防 |
| --- | --- | --- |
| 拼错列名不报错 | `errors` 默认 `'ignore'`，`rename(columns={'nope':'X'})` 静默无效 | 批量改名时传 `errors='raise'`，或改完核对列名 |
| 位置参数改错轴 | `df.rename({'a':'A'})` 作用在行上，列名没动 | 一律显式写 `columns=` / `index=` |
| `inplace=True` 接方法链 | 返回 `None`，见 3.25 | 不写 `inplace`，把返回值接住 |

**记忆点**：`rename` 是「按映射挑着改」，默认返回新对象；传标量给 Series 改的是 `name`，传字典改的是索引；`errors='raise'` 是批量改名时的安全带。

#### `replace()`：按值替换


##### 一句话定位：整值对整值的查表替换

`Series.replace` / `DataFrame.replace` 只干一件事：**把等于某个值的格子，换成另一个值**。

它和字符串的 `.str.replace` 不是一回事：`replace` 是**整值精确匹配**，`.str.replace` 是**子串匹配**。

##### 四种写法

| 写法 | 例子 | 效果 |
| --- | --- | --- |
| 单值换单值 | `s.replace(96, np.nan)` | 96 → `NaN` |
| 多值换同一值 | `s.replace([96, 98], np.nan)` | 96、98 都 → `NaN` |
| 键值对各换各的 | `s.replace({96: np.nan, 98: -1})` | 96 → `NaN`，98 → -1 |
| DataFrame 版 | `df.replace([96, 98], np.nan)` | **所有列**逐格匹配 |

```python
s = pd.Series([1, 96, 98, 5])
s.replace([96, 98], np.nan)      # [1.0, NaN, NaN, 5.0]
```

##### 和 `.str.replace` 的区别（最容易混）

| | `Series.replace` | `Series.str.replace` |
| --- | --- | --- |
| 匹配单位 | **整个值** | 值里的**子串** |
| 支持正则 | 要显式 `regex=True` | 原生支持 |
| 作用对象 | 任意 dtype | 只有字符串 |

```python
pd.Series(['196', '96']).replace(96, 0)          # 一个都不变：字符串 ≠ 整数 96
pd.Series(['196', '96']).str.replace('96', '0')  # ['100', '0'] ← 子串替换，两个都中
```

##### 返回值与 `inplace`

- 默认 `inplace=False`：返回**新的** Series / DataFrame，原对象不变
- `inplace=True`：原地改，返回 `None`

```python
s.replace(96, np.nan)                  # 原 s 不变
s.replace(96, np.nan, inplace=True)    # 原地改
# 别写 s = s.replace(..., inplace=True)：那样 s 会变成 None
```

##### 换成 `NaN` 会改 dtype

整数列装不下 `NaN`，替换后整列会变成 float：

```python
pd.Series([1, 96]).replace(96, np.nan)   # dtype: int64 → float64
```

本项目那三个逾期次数列本来是 `int64`，转完变 `float64`——这是正常的，不是错。

##### 坑清单

| 坑 | 现象 | 正确做法 |
| --- | --- | --- |
| 拿它当子串替换 | `['196', '96'].replace(96, 0)` 毫无变化 | 字符串用 `.str.replace` |
| 以为支持通配 | 想替换 `"0.*"` 这类模式却不动 | 加 `regex=True` |
| `inplace=True` 又赋值 | `s = s.replace(..., inplace=True)` 得到 `None` | 二选一 |
| 对整表直接 replace | 全表所有列的 96/98 都被换掉 | 先 `df[cols]` 选好列 |
| 以为 dtype 不变 | `int64` 变成 `float64` | 正常，`NaN` 只能存在浮点里 |

##### 一句话记忆

**`replace` 是"整值换整值"的查表操作，默认返回副本；它不认子串，也不认正则（除非显式 `regex=True`）。**

---


#### `pd.set_option()`：控制显示效果


```python
pd.set_option('display.max_columns', None)            # 显示所有列
pd.set_option('display.expand_frame_repr', False)     # 禁止宽表格折行
pd.set_option('display.width', 1000)                  # 加大显示宽度
pd.set_option('display.float_format', lambda x: '%.2f' % x)   # 统一两位小数、关掉科学计数法
```

- 只影响**显示**，不改数据本身。
- `float_format` 传的是一个函数，pandas 会拿它去格式化每一个浮点数。


#### `shift()`：把整列值沿行方向平移


**一句话**：`shift` 不改变行数、不改变索引标签，只把**值**整体往上或往下搬 n 行，空出来的位置补 `NaN`（或 `fill_value`）。它回答的是「这一行的上一行 / 下一行是什么」。

```python
Series.shift(periods=1, freq=None, axis=0, fill_value=None)
DataFrame.shift(periods=1, freq=None, axis=0, fill_value=None)
```

**参数与返回**

| 参数 | 默认 | 作用 | 本机实测（pandas 3.0.6） |
| --- | --- | --- | --- |
| `periods` | `1` | 平移几行；负数向上，0 不动 | `shift(0)` 原样返回、dtype 不变 |
| `freq` | `None` | 只对日期索引：**平移索引**而不是平移值 | 见下方 `freq` 小节 |
| `axis` | `0` | DataFrame 专用：0 按行、1 按列 | `axis=1` 时首列补 NaN |
| `fill_value` | `None` | 空位填什么；给了就不产生 NaN | `fill_value=0` 后 dtype 仍是 `int64` |

**返回值**：与输入同型（Series 进 Series 出、DataFrame 进 DataFrame 出），**长度不变、索引不变**。

**最小可运行代码**

```python
import pandas as pd

s = pd.Series([10, 20, 30, 40], index=list('abcd'), name='x')

s.shift()                  # 每行取上一行
s.shift(-1)                # 每行取下一行
s.shift(periods=2)         # 每行取上两行
s.shift(fill_value=0)      # 空位补 0，避免 NaN，也保住 int
```

**本机实测**

```text
s                           [10, 20, 30, 40]
s.shift()                   [NaN, 10.0, 20.0, 30.0]      dtype float64
s.shift(-1)                 [20.0, 30.0, 40.0, NaN]
s.shift(2)                  [NaN, NaN, 10.0, 20.0]
s.shift(8)                  [NaN, NaN, NaN, NaN]         periods ≥ 长度 → 全空
s.shift(0)                  [10, 20, 30, 40]             dtype 仍 int64
s.shift(fill_value=0)       [0, 10, 20, 30]              dtype int64
s.shift(-2, fill_value=-1)  [30, 40, -1, -1]
```

**方向：正数往下、负数往上**

| 写法 | 每一行拿到的是 | 别名 | 典型用途 |
| --- | --- | --- | --- |
| `shift(1)` / `shift()` | 上一行的值 | lag-1 | 环比、滞后特征 |
| `shift(-1)` | 下一行的值 | lead-1 | 前后对比、找下一笔 |
| `shift(k)` | 上 k 行 | lag-k | 多期滞后 |
| `shift(-k)` | 下 k 行 | lead-k | 反向对齐 |

记忆方式：**`shift` 搬的是值，不是行**——索引原地不动，所以「b 行的值是原来的 a 行」就等于 b 取上一行。

**`fill_value`：避免 NaN，也保住 dtype**

整数列一旦出现 `NaN` 就自动升成 `float64`（实测 `shift()` 后 dtype 从 `int64` 变成 `float64`）；给了 `fill_value` 就不会产生缺失，dtype 保持原样（实测 `fill_value=0` 后仍是 `int64`）。做滞后特征回填原表时，这比先 `shift()` 再 `.fillna(0)` 更省事——后者要先升类型再降回来。

**DataFrame：`axis` 决定平移方向**

```python
df.shift()              # 按行：首行补 NaN，各列一起往下走
df.shift(axis=1)        # 按列：首列补 NaN，值向右搬
df.shift(fill_value=0)  # 首行补 0
```

实测 `{'a': [1,2,3], 'b': [4,5,6]}` 做 `shift(axis=1)`：`a` 整列 NaN、`b` 拿到原来的 `a`；混合 dtype 时列的 dtype 跟着值一起搬（`a` 变 `float64`、`b` 仍是 `int64`）。

**`freq`：平移索引，不是平移值**

只对 `DatetimeIndex` / `PeriodIndex` / `TimedeltaIndex` 生效：

```python
idx = pd.date_range('2026-01-01', periods=3, freq='D')
ts = pd.Series([1, 2, 3], index=idx)

ts.shift()             # 索引不变，值变 [NaN, 1, 2]
ts.shift(freq='D')     # 值不变 [1, 2, 3]，日期整体 +1 天
```

实测 `shift(freq='D')` 后索引变成 `2026-01-02 / 03 / 04`，值仍是 `[1, 2, 3]` 且 dtype 保持 `int64`；PeriodIndex 用 `freq='M'` 会整体后移一个月。

普通 `Index` 上传 `freq` 会报 `NotImplementedError: This method is only implemented for DatetimeIndex, PeriodIndex and TimedeltaIndex; Got type Index`。

**组内平移：`groupby.shift()`**

```python
df.groupby('grp')['v'].shift()    # 每组各自平移，组首补 NaN
# grp = [A, A, B, B]，v = [1, 2, 10, 20] → [NaN, 1.0, NaN, 10.0]
```

返回的是与原表等长的 Series，可以直接 `df['v_lag'] = df.groupby('grp')['v'].shift()`。做「同一客户上一期」这类对比必须用它；直接 `df['v'].shift()` 会把上一组的末行串到下一组的组首。

**和 `diff` / `roll` 的分工**

| 写法 | 长度 | 边界 | 是否保留索引 | 用途 |
| --- | --- | --- | --- | --- |
| `s.shift()` | 不变（n） | 补 NaN | 保留 | 滞后特征、前后对比 |
| `s.diff()` | 不变（n） | 首个 NaN | 保留 | 一阶差分 |
| `np.diff(s)` | **n−1** | 不补 | 丢弃 | 数缝隙、游程 |
| `np.roll(s, 1)` | 不变 | **首尾循环**，不出 NaN | 丢弃 | 循环平移 |

两条实测关系：

- `s - s.shift()` 与 `s.diff()` **完全一致**（都是 `[NaN, 10.0, 10.0, 10.0]`）——`diff()` 内部就是「当前减上一行」。
- `np.roll([1,2,3], 1)` 得到 `[3, 1, 2]`：末尾跑到开头，**不会补 NaN**。想要「断档」而不是「循环」，就必须用 `shift`。

**六个坑**

| 坑 | 现象 | 正确做法 |
| --- | --- | --- |
| 整数列 shift 后变浮点 | `int64 → float64`（首行是 NaN） | 要保整数就写 `fill_value=0` |
| 以为 shift 会移动索引 | 索引标签原地不动，只有值在动 | 要移日期用 `freq='D'` |
| 普通索引上写 `freq` | `NotImplementedError: ... Got type Index` | 先 `set_index` 成 DatetimeIndex |
| 分类列填新类别 | `TypeError: Cannot setitem on a Categorical with a new category (z), set the categories first` | 先把新值加进 `categories`，或填已有类别 |
| 以为 shift 会删行 | 行数不变，只是首 / 尾多了空值 | 想减少行数用 `np.diff` 或 `dropna()` |
| 分组对比直接 `df['v'].shift()` | 上一组末行串到下一组组首 | 用 `groupby('grp')['v'].shift()` |

**一句话记忆**：`shift` 只搬值、不搬行；正数向下取「上一行」，负数向上取「下一行」；要保 dtype 就给 `fill_value`，要移动日期就用 `freq`。


#### `to_numpy()`：把 Series 变成 ndarray


**1. 三个对象的本质区别**

| 对象 | 例子 | 带索引吗 | 算差分的结果 |
| --- | --- | --- | --- |
| `list` | `[0, 1, 1, 0]` | 无 | 不能直接算，没有减法语义 |
| `Series` | `s` | **有**（`Index`） | 交给 numpy 时按存储顺序转成 ndarray |
| `ndarray` | `arr` | 无，只有**位置** | 纯位置差分 |

**2. 游程检验要的是「位置相邻」，不是「索引相邻」**

`train_set` 用 `pd.read_csv(..., index_col=0)` 读入，索引就是原始行号 1~150000。一旦做过 `drop_duplicates()`、`sample()`、`sort_values()`，索引就会出现**空洞甚至乱序**。

Series 传给 numpy 函数时，按**当前存储顺序**取值，不按索引值排序。实测：给 Series 换上 `[10,20,...,80]` 的乱序索引，`np.diff` 输出仍是 `[1 0 -1 0 0 1 -1]`，与无索引时一致。

**但这恰恰是危险之处**：结果「碰巧对」，是因为 pandas 没有按索引对齐。换成 pandas 自己的 `s.diff()`，语义就变了。所以显式 `to_numpy()` 是在声明一件事——**从这里开始，我只认位置，不认索引**。

**3. 三种转换写法**

| 写法 | 返回类型 | 说明 |
| --- | --- | --- |
| `s.to_numpy()` | `np.ndarray` | **推荐**，可传 `dtype=`、`copy=` |
| `s.values` | `np.ndarray`（或扩展数组） | 旧写法，返回类型不稳定 |
| `s.array` | `NumpyExtensionArray` | pandas 扩展数组，不是 ndarray |

**4. pandas 3.0 的只读陷阱（实测）**

```python
s = pd.Series([1, 2, 3])
arr = s.to_numpy()
arr[0] = 99          # ValueError: assignment destination is read-only
```

pandas 3.0 的 Copy-on-Write 下，`to_numpy()` 默认返回**只读视图**（`arr.flags.writeable == False`）。要改必须：

```python
arr = s.to_numpy(copy=True)   # writeable == True
```

游程检验只读不写，不受影响；但要知道这个行为，否则以后想在数组上原地改会突然报错。


#### `tolist()`：Series / Index → 普通 Python 列表


```python
mask[mask].index[:20].tolist()   # Index([0, 3, 7, ...], dtype='int64') → [0, 3, 7, ...]
```

- **作用**：`.index`、`.values`、Series 都是 pandas / numpy 的包装对象，`tolist()` 会逐元素转换成 Python 原生类型，返回 `list`。
- **为什么转**：① 打印干净，不带 `Index([...], dtype='int64')` 外壳；② 写 JSON、日志、报告时原生类型不会序列化失败；③ 交给纯 Python 函数时行为可预期。
- **不要拿它算数**：转成 list 就失去向量化能力，后续筛选仍应使用布尔 Series。
- 对照：`list(series)` 也能转，但 `tolist()` 更快，并且会把 `np.int64` 这类 numpy 数值转成 Python 的 `int`。


#### `value_counts()`：取值频数与占比


```python
train_set['SeriousDlqin2yrs'].value_counts()                  # 每个取值的条数
train_set['SeriousDlqin2yrs'].value_counts(normalize=True)    # 换成占比
```

- `normalize=True`：返回比例而不是条数，分母是**非缺失**条数（缺失默认不计数，除非 `dropna=False`）。


#### 布尔索引：用条件筛行


```python
# 单条件：中括号内直接放布尔序列
orders[orders > 20]

# 多条件：每个条件用括号括起来，用 & / | 连接
train_set['age'][(train_set['age'] < 18) | (train_set['age'] > 110)]
```

注意：多条件必须用 `&`、`|`、`~`，不能用 `and`、`or`、`not`；每个条件要单独加括号。

**同一套语法放到等号左边，就是批量赋值**，而不只是筛行：

```python
b = pd.Series([1.0, 2.0, np.nan, 4.0])
b[b.isna()] = 99      # 缺失位改成 99
b[b > 2] = 0          # 大于 2 的改成 0
```

- 右边可以是标量，也可以是与 `b` 等长的 Series / 数组。
- 只有 `b` 本身是独立对象时才安全地改在原地；若 `b` 是 `df['col']` 这类切片，可能落到副本上并报 `SettingWithCopyWarning`，稳妥写法是 `df.loc[mask, 'col'] = v`。
- 对齐方式取决于 `b` 的类型：`b` 是 Series 时按**索引标签**对齐，是 ndarray 时按**位置**对齐。索引被打乱过，两者结果会不同。
- 实测：`pd.cut(pd.Series([1., 2., np.nan]), [0, 1.5, np.inf], right=False, labels=False).astype(float)` 得到 `[0.0, 1.0, nan]`，再执行 `b[b.isna()] = 99` 得到 `[0.0, 1.0, 99.0]`，无警告。

**记忆点**：中括号里放布尔序列，放等号右边是「挑出来」，放等号左边是「改掉」；前提始终是掩码与目标等长、索引对得上。


### 1.4 scipy

#### `chi2`：卡方分布对象，`.sf` 算的就是 p 值


```python
from scipy.stats import chi2 as chi2_dist     # 起别名，免得和 chisquare 混淆
p_val = chi2_dist.sf(chi_stat, df=k - 1)
```

**这行代码里出现的四样东西**

| 片段            | 是什么                                 | 说明                                                                                      |
| --------------- | -------------------------------------- | ----------------------------------------------------------------------------------------- |
| `chi2_dist`   | 一个**分布对象**，不是"检验函数" | `scipy.stats.chi2` 是 `chi2_gen` 的实例（继承 `rv_continuous`），自带一整套分布方法 |
| `.sf(x, ...)` | survival function，生存函数            | `= P(X > x)`，右尾概率；卡方检验的 p 值就是它                                           |
| `chi_stat`    | 位置参数 `x`                         | 传统计量的观测值；标量、数组都行                                                          |
| `df=k - 1`    | **形状参数**（自由度）           | 卡方只有这一个参数；用关键字写最稳，位置传也对：`chi2_dist.sf(3.84, 1)`                 |

**为什么是右尾**：卡方统计量衡量"偏离大小"，只有**越大越异常**，所以 p 值 = `P(χ² ≥ 观测值)`。用 `cdf` 求的是"比它更小"的概率，方向反了。

**`.sf` 与 `1 - cdf` 在数值上不等价**

```python
1 - chi2_dist.cdf(80, 1)     # 0.0              右尾太小，被浮点减法吃光
chi2_dist.sf(80, 1)          # 3.744e-19        直接算右尾，保得住
```

**常用方法全家桶**（scipy 所有分布通用，换成 `t`、`f`、`norm` 也是这套）

| 方法                                     | 含义                 | 对应到本项目                    |
| ---------------------------------------- | -------------------- | ------------------------------- |
| `pdf(x, df)`                           | 概率密度             | 画卡方曲线                      |
| `cdf(x, df)`                           | 左尾 `P(X ≤ x)`   | 一般不用它算 p 值               |
| `sf(x, df)`                            | 右尾 `P(X > x)`    | **p 值**                  |
| `logsf(x, df)`                         | `ln sf`            | p 值小于 `1e-300` 时不溢出    |
| `ppf(q, df)`                           | 左尾分位数           | `ppf(0.95, 1)` = 95% 临界值   |
| `isf(q, df)`                           | 右尾分位数           | `isf(0.05, 1)` = 同一根临界线 |
| `rvs(df, size, random_state)`          | 生成服从卡方的随机数 | 置换 / 模拟自检                 |
| `mean(df)` / `var(df)` / `std(df)` | 均值 / 方差 / 标准差 | 见下                            |

**实测（SciPy 1.18.1）**

```python
chi2_dist.sf(3.84, 1)                  # 0.05004352
chi2_dist.isf(0.05, 1)                 # 3.84145882   95% 临界值
chi2_dist.ppf(0.95, 1)                 # 3.84145882   与上一行是同一条线
chi2_dist.sf([1, 3.84, 10], 1)         # [0.31731051 0.05004352 0.0015654 ]   x 可传数组
chi2_dist.sf([1, 2, 3], [1, 2, 3])     # [0.31731051 0.36787944 0.39162518]  df 也能广播
chi2_dist.mean(10), chi2_dist.var(10)  # (10.0, 20.0)   方差恒等于 2 × 均值
chi2_dist.logsf(80, 1)                 # -42.4289，等于 ln(3.744e-19)
```

`var / mean ≡ 2` 正是《Credits_EDA_EDA统计原理.md》2.7 第八节判断"这个统计量是不是卡方"的硬指标：`var/mean` 一旦不是 2，改自由度也救不回来。

**冻结分布**：把 `df` 固定住，后面反复调用就不用每次都写

```python
d = chi2_dist(df=10)
d.sf(3.84)      # 0.9542763043207358，等价于 chi2_dist.sf(3.84, 10)
d.mean()        # 10.0
```

**一句话记忆**：`chi2` 是**分布**、`sf` 是**右尾**、`df` 是**唯一参数**；求 p 值永远用 `sf`，查临界值用 `isf`。


#### `chi2_contingency()`：列联表独立性检验


```python
from scipy.stats import chi2_contingency
chi2_val, p_val, dof, expected = chi2_contingency(observed, correction=True)
```

- `observed`：二维**频数表**（列联表），用 `pd.crosstab` 生成
- `correction`：2×2 表的 Yates 连续性校正，**默认开启**
- 返回四件：统计量、p 值、自由度、期望频数表

**期望频数怎么来**：`expected[i, j] = 行合计 × 列合计 / 总数`

```python
tab = np.array([[10, 20], [30, 40]])
chi2_contingency(tab)
# statistic=0.4464, pvalue=0.5040, dof=1,
# expected_freq=array([[12., 18.], [28., 42.]])
```

**Yates 校正会让统计量变小**

```python
chi2_contingency(tab, correction=True).statistic     # 0.4464
chi2_contingency(tab, correction=False).statistic    # 0.7937
```

要跟手算对齐就传 `correction=False`；2×2 且样本量小时保留默认更稳。

**自由度 = (行数 − 1) × (列数 − 1)**

```python
chi2_contingency(np.array([[10, 20, 30], [30, 40, 50]])).dof   # 2
```

**输入必须非负**

```python
chi2_contingency(np.array([[10, 20], [30, -1]]))
# ValueError: All values in `observed` must be nonnegative.
```

**本项目用法（步骤 7）**

```python
tab = pd.crosstab(train_set['MonthlyIncome'].isna(),
                  train_set['NumberOfDependents'].isna())
chi2_val, p_val, dof, expected = chi2_contingency(tab)
```

这里问的是"两列缺失是否同时发生"；换成"分类型特征 × 目标"就是步骤 8 的同一套工具。

##### 返回值是命名元组，四种取法都行

```python
r = chi2_contingency(tab)
r.statistic, r.pvalue, r.dof, r.expected_freq      # 按属性取
chi2_val, p_val, dof, expected = chi2_contingency(tab)   # 或直接解包四个
```

本机实测类型名为 `Chi2ContingencyResult`；属性名是 `expected_freq`，不是 `expected`。

##### `lambda_`：换统计量家族

| 取值 | 统计量 | 本机实测（`[[10,20],[30,40]]`） |
| --- | --- | --- |
| `'pearson'`（默认） | 传统卡方 | 0.4464，p = 0.5040 |
| `'log-likelihood'` | G 检验（似然比） | 0.4507，p = 0.5020 |

一般保持默认；换过就必须在报告里注明，否则和别人的卡方值对不上。

##### 先用 `expected.min()` 判断能不能用卡方

```python
chi2_contingency(np.array([[10, 20], [30, 40]])).expected_freq
# array([[12., 18.], [28., 42.]])   min = 12 ≥ 5，可以用
```

| 条件 | 处理 |
| --- | --- |
| 所有期望频数 ≥ 5 | 直接用卡方 |
| 有格子 < 5（2×2） | 换 `fisher_exact` |
| 有格子 = 0 | 会直接报错，见 3.22 |

```python
from scipy.stats import fisher_exact
fisher_exact(np.array([[10, 20], [30, 40]]))
# SignificanceResult(statistic=0.6667, pvalue=0.5045)
```

`fisher_exact` 只接受 2×2，返回的是优势比 + p 值，没有卡方统计量。

##### 和 `pd.crosstab` 配合的三个参数

| 参数 | 作用 | 本机实测 |
| --- | --- | --- |
| `dropna=False` | 把 `NaN` 也当成一个类别保留 | 默认会整行丢掉 `NaN`；加 `dropna=False` 后多出一行 `NaN` |
| `normalize='index'` | 行内占比（每行和 = 1） | 直接得到各组缺失率，不用再手算分母 |
| `margins=True` | 加「All」行列合计 | 便于核对总数是否等于样本量 |

布尔行索引的顺序是 `[False, True]`，不是 `[True, False]`：

```python
pd.crosstab(s.isna(), flag).index      # Index([False, True])
```

要固定成「缺失在前」，得自己 `reindex(index=[True, False])`。

##### 输入是 DataFrame 也行

`chi2_contingency` 内部会 `np.asarray`，所以 `pd.crosstab` 的返回可以直接传进去，不用手动转 array。

##### 一句话记忆（补充）

返回的是对象，属性名是 `expected_freq` 不是 `expected`；默认算 Pearson；先看 `expected.min()` 再决定用卡方还是 Fisher。


#### `chisquare()`：现成的拟合优度检验


```python
from scipy.stats import chisquare
res = chisquare(f_obs, f_exp=None, ddof=0, axis=0)
```

| 参数      | 含义                                               | 默认          |
| --------- | -------------------------------------------------- | ------------- |
| `f_obs` | 观测频数（一维或二维数组）                         | 必填          |
| `f_exp` | 期望频数，形状要与 `f_obs` 一致；不传 = 均匀期望 | `None`      |
| `ddof`  | 自由度调整量：估了几个参数就传几                   | `0`         |
| `axis`  | 二维输入时沿哪条轴做检验                           | `0`（按列） |

**返回的是具名元组**，两种取法都行

```python
res = chisquare([8, 10, 12, 10], f_exp=[10, 10, 10, 10])
res             # Power_divergenceResult(statistic=0.8, pvalue=0.8494670333918255)
res.statistic   # 0.8
res.pvalue      # 0.8494670333918255
chi2_val, p_val = res      # 也可以直接拆开
```

**不传 `f_exp` 就是"均匀期望"**

```python
chisquare([10, 10, 10, 10])    # statistic=0.0, pvalue=1.0
```

**`Σf_exp` 必须等于 `Σf_obs`**，差一点就报错（最容易和手算对不上的地方）

```python
chisquare([10, 10, 10, 10], f_exp=[10, 10, 10, 9])
# ValueError: For each axis slice, the sum of the observed frequencies must agree
#             with the sum of the expected frequencies ... percent differences are: [0.02564103]
```

所以要传**频数**、不是**比例**；手上只有比例时先乘 `f_obs.sum()`。本项目 `np.full(K, obs.sum() / K)` 就是为了保证这个等式。

**`ddof`：估了参数就要减自由度**

```python
chisquare([8, 10, 12, 10], f_exp=[10, 10, 10, 10])          # df=3, p=0.8495
chisquare([8, 10, 12, 10], f_exp=[10, 10, 10, 10], ddof=1)  # df=2, p=0.6703
```

**二维输入按列各做一次检验**

```python
chisquare(np.array([[10, 20], [30, 40]]))
# statistic = array([10.        ,  6.66666667])
# pvalue    = array([ 0.0015654 ,  0.00982327])
```

**⚠ 口径提醒**：它内部固定算 `Σ(f_obs − f_exp)² / f_exp`，分母是**期望频数**，也就是 2.4 第八节说的"多项分布口径"。本项目是超几何、`p = 0.196`，分母必须换成真实方差 `E(1−p)`，所以**不能直接拿 `chisquare` 交差**，要自己写 `np.sum(((obs − E) / sd) ** 2)`。

**一句话记忆**：`chisquare` = 现成的 Pearson 卡方；分母固定为 `f_exp`，`ddof` 管自由度，`axis` 管二维。


#### `ecdf()`：把样本变成经验 CDF / CCDF 对象

```python
import numpy as np
from scipy import stats

x = np.array([1, 2, 2, 3, 5])
res = stats.ecdf(x)                  # 样本 → ECDFResult
res.cdf.quantiles, res.cdf.probabilities
res.sf.quantiles, res.sf.probabilities
res.sf.evaluate(np.array([2, 4]))    # 任意点取值
```

**参数与返回**：

| 项 | 内容 | 说明 |
| --- | --- | --- |
| 参数 `sample` | 一维 array-like 或 `CensoredData` | 有删失数据就走 Kaplan–Meier |
| `res.cdf` | 经验 CDF | `.quantiles` 唯一取值、`.probabilities` 累积概率 |
| `res.sf` | 经验 CCDF（生存函数） | 同一批 `quantiles`，概率是 `1 − CDF` |
| `.evaluate(x)` | 在任意点取值 | 阶梯函数，区间内取左端概率 |
| `.confidence_interval()` | 默认 95% CI，`method='linear'` 或 `'log-log'` | 尾部用 `'log-log'`；最右点返回 `NaN`（见 3.20） |
| `.plot(ax=None)` | 画阶梯线，默认 `where='post'` | 双对数要自己设 `ax.set_xscale('log')` / `set_yscale('log')` |
| `.quantiles` / `.probabilities` | numpy 数组 | 可直接喂 `plt.loglog` |

**实测（SciPy 1.18.1）**

```python
res = stats.ecdf(np.array([1, 2, 2, 3, 5]))
res.cdf.quantiles, res.cdf.probabilities   # (array([1., 2., 3., 5.]), array([0.2, 0.6, 0.8, 1. ]))
res.sf.quantiles, res.sf.probabilities     # (array([1., 2., 3., 5.]), array([0.8, 0.4, 0.2, 0. ]))
res.sf.evaluate(np.array([2, 4]))          # [0.4  0.2]
```

两句要点：

1. `quantiles` 是**唯一值**：`2` 出现两次只算一行，和手算 rank 的「一行一个点」不同；画出来是阶梯不是散点。
2. `sf` 的尾端概率是 **0**（CDF 到 1），不是手算 rank 的 `1/n`——尾端丢点与修正见 3.20。

> 理论分布（`norm`、`genpareto` 等对象）的 `sf()` / `logsf()` 见本组 `chi2` 一节；`ecdf()` 给的是**经验**分布，两者别混。

#### `mannwhitneyu()`：两独立样本的秩和检验，返回 U 与 p

```python
import numpy as np
from scipy.stats import mannwhitneyu

a = np.array([3, 5])
b = np.array([1, 2, 4])

r = mannwhitneyu(a, b, alternative='two-sided')
r                                   # MannwhitneyuResult(statistic=np.float64(5.0), pvalue=np.float64(0.4))

U, p = r.statistic, r.pvalue
cles = U / (len(a) * len(b))         # U 随样本量线性增长，除掉才是效应量
cles                                 # 0.8333333333333334
2 * cles - 1                         # 0.6666...：rank-biserial，公式见《Credits_EDA_EDA统计原理.md》2.18
```

| 参数 | 作用 | 默认 |
| --- | --- | --- |
| `x`, `y` | 两组独立观测 | 无 |
| `alternative` | `'two-sided'` / `'less'`（x 随机小于 y）/ `'greater'` | `'two-sided'` |
| `method` | `'auto'`（小样本精确、大样本渐近）/ `'exact'` / `'asymptotic'` | `'auto'` |
| `use_continuity` | 渐近法下的连续性校正 | `True` |
| `nan_policy` | `'propagate'` / `'omit'` / `'raise'` | `'propagate'` |
| 返回 | `MannwhitneyuResult(statistic, pvalue)`；**`statistic` 是 `x` 那一组的 U**，不是 `min(U₁,U₂)` | — |

**本机实测**（Python 3.14.4 / scipy 1.18.1 / numpy 2.5.4），输入 `a=[3,5]`、`b=[1,2,4]`：

```python
mannwhitneyu(a, b).statistic                    # 5.0：a 组赢过 b 组 5 次
len(a) * len(b) - mannwhitneyu(a, b).statistic  # 1.0：另一组的 U，两者恒等于 n₁n₂
mannwhitneyu(a, b, alternative='less').pvalue   # 0.9
mannwhitneyu(a, b, alternative='greater').pvalue # 0.2
mannwhitneyu(a, b, alternative='two-sided').pvalue # 0.4
mannwhitneyu(a, b, method='exact').pvalue      # 0.4
mannwhitneyu(a, b, method='asymptotic').pvalue # 0.3864762307712327
```

**大样本下 p 与效应量会分道扬镳**（同一环境的模拟数据，非项目数据）：

```python
rng = np.random.default_rng(0)
big_a = rng.normal(0, 1, 75000)
big_b = rng.normal(0.02, 1, 74500)
rb = mannwhitneyu(big_a, big_b)
rb.statistic                                    # 2764861424.0
rb.pvalue                                       # 0.0005352429414658411
rb.statistic / (len(big_a) * len(big_b))        # 0.4948297850559284
```

`p < 0.001` 但 CLES 只有 `0.4948`（几乎贴着 0.5）——**p 只回答「有没有」，效应量才回答「有多大」**；U 本身高达 27 亿，绝不能拿来排序。

| 坑 | 实测表现 | 怎么防 |
| --- | --- | --- |
| 输入含 NaN | 默认 `nan_policy='propagate'`：`statistic` 与 `pvalue` **都是 nan，且不报错** | 先逐列去掉 NaN，或显式 `nan_policy='omit'`（实测 U=3.0, p=1.0）/ `'raise'`（实测 `ValueError: The input contains nan values`） |
| `method='exact'` 遇上 ties | 实测不报错，但 p 与 `auto` 不同（ties 样本：auto `0.5668`、exact `0.6286`） | 有并列值时用 `auto` / `asymptotic`，别手动指定 exact |
| 把 U 当效应量 | 样本量一变就没法跨变量比 | 一律换算 CLES 或 rank-biserial |
| `alternative` 方向选反 | 同一数据 `less` 的 p=0.9、`greater` 的 p=0.2 | 只要 p 值就 `'two-sided'`；**算 AUC 一律 `'greater'` 且坏组放第一参数**（见 2.17） |
| 两组不独立（配对设计） | 该用 `wilcoxon()`，不是本函数 | 先确认样本是否独立 |

**记忆点**：`mannwhitneyu(a, b)` 返回的是 **a 那一组的 U**；`U/(n₁n₂)` 才是「a 的观测大于 b 的概率」（CLES，H₀ 下 = 0.5）；含 NaN 默认静默返回 nan。`alternative` 只改 `pvalue`、**不改 `statistic`**（本机三档实测 `statistic` 都是 `5.0`，p 分别 `0.9` / `0.2` / `0.4`）。把分组换成「坏 vs 好」，`U/(n₁n₂)` 就是 AUC，两条算法的对账与工程写法见 2.17。统计原理、H₀ 的严格表述与方差推导见《Credits_EDA_EDA统计原理.md》2.18。

#### `power_divergence()`：卡方家族的统一入口


`chisquare` 其实就是它 `lambda_=1` 的特例。

```python
from scipy.stats import power_divergence
res = power_divergence(f_obs, f_exp=None, ddof=0, axis=0, lambda_=1)
```

`lambda_` 是 Cressie–Read 幂族参数，管"怎么量偏离"；**零分布不变，仍是卡方**。

| `lambda_`                       | 检验名           | 统计量              | 实测（`O=[8,10,12,10]`, `E=10`） |
| --------------------------------- | ---------------- | ------------------- | ------------------------------------ |
| `1` / `'pearson'`             | Pearson χ²     | `Σ(O−E)²/E`    | 0.8000                               |
| `0` / `'log-likelihood'`      | G 检验（似然比） | `2ΣO·ln(O/E)`   | 0.8054                               |
| `-0.5` / `'freeman-tukey'`    | Freeman–Tukey   | `4Σ(√O−√E)²` | 0.8102                               |
| `-1` / `'mod-log-likelihood'` | 修正对数似然     | `2ΣE·ln(E/O)`   | 0.8164                               |
| `-2` / `'neyman'`             | Neyman 修正      | `Σ(O−E)²/O`    | 0.8333                               |
| `2/3` / `'cressie-read'`      | Cressie–Read    | 文献推荐的折中幂    | 0.8012                               |

```python
power_divergence([8, 10, 12, 10], f_exp=[10, 10, 10, 10], lambda_=1)   # 0.8
power_divergence([8, 10, 12, 10], f_exp=[10, 10, 10, 10], lambda_=0)   # 0.8054
```

EDA 阶段用 Pearson 就够，知道它们同一家族、p 值几乎一致即可；写论文提"稳健性"时可以拿 G 检验做旁证。

**四个入口怎么选**

| 场景                          | 用哪个                                |
| ----------------------------- | ------------------------------------- |
| 手上只有统计量，要 p 值       | `chi2.sf(统计量, df)`               |
| 有观测 / 期望频数，做拟合优度 | `chisquare`（注意分母是 `f_exp`） |
| 列联表独立性、两列是否相关    | `chi2_contingency`                  |
| 想换偏离度量（G 检验等）      | `power_divergence`                  |

**一句话记忆**：`chi2` 管分布、`chisquare` 管拟合优度、`chi2_contingency` 管列联表、`power_divergence` 是它们的共同引擎。


#### `sf()` / `logsf()`：任意分布对象的 CCDF 与对数 CCDF

```python
from scipy import stats

stats.norm.sf(1.96)                 # 标准正态的 CCDF
stats.norm.logsf(10)                # 极尾的对数 CCDF
stats.genpareto.sf(100, c=0.2)      # GPD；c 就是 L0-C 里的 ξ
```

**参数与返回**：

| 项 | 内容 |
| --- | --- |
| `x` | 分位点，标量 / 数组都行 |
| `loc` / `scale` | 位置 / 尺度参数，所有分布通用 |
| 形状参数 | GPD 是 `c`（即 ξ）；`chi2` 是 `df`；`norm` 没有 |
| 返回 | 标量或 ndarray，与 `x` 同形 |

**实测（SciPy 1.18.1）**

```python
stats.norm.sf(1.96)                 # 0.024997895148220435
stats.norm.sf(10)                   # 7.61985302416047e-24
1 - stats.norm.cdf(10)              # 0.0                  ← 浮点减法把尾巴吃光
stats.norm.logsf(10)                # -53.23128515051248
stats.genpareto.sf(100, c=0.2)      # 2.4485192702139354e-07
```

要点：**`sf` 不是 `1 - cdf`**——极尾时 `cdf` 已经是 1，减完变 0；`sf` 直接算右尾，`logsf` 再稳一层（概率小到 `1e-300` 以下也不溢出）。所有 `rv_continuous` 对象都带这两个方法，全套方法表见本组 `chi2` 一节。

一句话记忆：**理论分布用 `sf` 算尾巴、用 `logsf` 算极尾；经验分布用 `ecdf()` 的 `.sf`，但尾端会掉到 0（3.20）。**

### 1.5 seaborn

#### `sns.countplot()`：数每个类别的样本数，画成柱子

```python
sns.countplot(data=None, x=None, y=None, hue=None,
              order=None, hue_order=None, orient=None,
              palette=None, dodge=True, ax=None)
```

一句话：**它不画分布，只画"每个类别有几个样本"**——柱子高度就是该类的计数。

**关键参数**：

| 参数 | 作用 |
| --- | --- |
| `x` / `y` | 类别放在横轴还是纵轴（`y=` 就是横向条形图） |
| `hue` | 再按第二个变量分组，每组一排柱子 |
| `order` | **指定类别顺序**，不传则按出现顺序 |
| `orient` | `'v'` 竖 / `'h'` 横 |
| `ax` | 指定子图（注意是 `ax` 单数） |

**返回**：一个 `Axes` 对象（不是 Figure），所以可以直接在上面继续加标注。

**在柱子上标出具体数目**（最常用的一段）：

```python
ax = sns.countplot(data=df, x='NumberOfDependents')
ax.bar_label(ax.containers[0], fmt='%d', padding=2, fontsize=8)
```

| 写法 | 说明 |
| --- | --- |
| `ax.containers[0]` | 第一组柱子的容器（`countplot` 只有一组时就是它） |
| `fmt='%d'` | 整数格式；要千分位写 `fmt='{:,.0f}'` |
| `padding=2` | 数字离柱顶的像素距离 |
| `fontsize=8` | 类别多时调小，避免挤爆 |

**有 `hue` 时容器不止一个**，要循环：

```python
ax = sns.countplot(data=df, x='col', hue='SeriousDlqin2yrs')
for c in ax.containers:
    ax.bar_label(c, fmt='%d', fontsize=7)
```

**四个常用套路**：

```python
# ① 按计数从大到小排
ax = sns.countplot(data=df, x='col',
                   order=df['col'].value_counts().index)

# ② 横向，类别名长时更好读
ax = sns.countplot(data=df, y='col')

# ③ 类别多到挤不下，把标签转 90 度
plt.xticks(rotation=90)

# ④ 只要前 N 类，先筛数据再画
top = df['col'].value_counts().head(10).index
sns.countplot(data=df[df['col'].isin(top)], x='col')
```

**四个注意**：

| 注意 | 说明 |
| --- | --- |
| 默认顺序是**出现顺序**，不是计数大小 | 想看排行要显式传 `order=` |
| `countplot` **自动忽略 `NaN`** | 图上不显示缺失，报告里要另注明缺失数 |
| 它只给**计数**，不给比例 | 要比例：`sns.barplot(x=..., y=df['col'].value_counts(normalize=True))` |
| 类别过多会让柱子细如发丝 | 先 `value_counts()` 看分布，再决定是否只画 top-N |

> **输入边界**：`countplot` 只接受**一行一条的原始观测**；把 `value_counts()` 的结果（或其 `.index`）喂给它，每根柱都会变成 1（实测与根因见 3.18）。

#### `sns.ecdfplot()`：经验累积分布图（`complementary=True` 就是 CCDF）

```python
sns.ecdfplot(data=None, *, x=None, y=None, hue=None, weights=None,
             stat='proportion', complementary=False,
             log_scale=None, ax=None)
```

一句话：**它画累积比例随取值变化的阶梯线**；`complementary=True` 画 `1 − CDF`，即 CCDF。单变量直接给 `x=`。

**关键参数**：

| 参数 | 作用 |
| --- | --- |
| `x` / `y` | 变量放哪根轴；单变量只用 `x` |
| `hue` | 按另一列分组，每组一条线 |
| `weights` | 每行的权重 |
| `stat` | `'proportion'`（默认）/ `'percent'` / `'count'` |
| `complementary` | `True` → `1 − CDF`，就是 CCDF |
| `log_scale` | `True` 或 `(x, y)` 二元组；双对数要写 `(True, True)` |
| `ax` | 复用子图 |

**返回**：`Axes`（不是 Figure）。

**最小可运行代码**

```python
import numpy as np
import seaborn as sns

x = np.array([1, 2, 2, 3, 5])
ax = sns.ecdfplot(x=x, complementary=True, log_scale=(True, True))
ax.set_ylabel('P(X > x)')
```

**实测（seaborn 0.13.2）**

```python
ax.get_xscale(), ax.get_yscale()        # ('log', 'log')
line = ax.get_lines()[0]
line.get_xdata()                        # [0. 1. 2. 2. 3. 5.]
line.get_ydata()                        # [1.  0.8 0.6 0.4 0.2 0. ]
line.get_drawstyle()                    # 'steps-post'
```

**三个注意**：

1. `log_scale` **只改坐标轴，不改计算**；只传 `True` 时 y 轴仍是线性的。
2. `complementary=True` 的尾端 y = 0，log 轴上最后一点画不出来（见 3.20）；要保住最极端点改用手算 rank。
3. `stat='count'` 时纵轴是条数、不是概率，此时它不算 CCDF。

#### `sns.heatmap()`：把二维矩阵画成色块图


```python
sns.heatmap(train_set.sample(2000, random_state=42).isna(), cbar=False, cmap='Blues')
```

- **输入**：二维数值矩阵（DataFrame 最自然），行 = 样本、列 = 特征；布尔值会被当作 0/1 处理。
- **读图**：颜色深浅对应数值大小。`isna()` 的结果里"缺失 = 1"，所以**整列同色偏深**说明该列大量缺失，**整行同色偏深**说明该样本多个字段一起缺失。
- **常用参数**：`cbar=False` 关掉右侧色条（0/1 矩阵不需要）；`cmap` 选配色；`annot=True` 在格子里写数值（矩阵大时会糊成一片，不要开）。
- **本项目注意**：14 万行直接画会糊掉，先 `sample()` 抽样。更专业的缺失可视化是 `missingno` 库的 `msno.matrix`，当前环境未安装，`heatmap` 已够用。
- **别混淆**：`heatmap` 画的是"你传进去的那个矩阵"，不是"相关性专用图"；画相关性要先传 `df.corr()`。


#### `sns.histplot()` 与 `boxplot()`：直方图与箱线图（`countplot` 见上一节）


```python
sns.histplot(data=data.dropna(), x=i, kde=True, bins='auto', ax=axes[fig_count])  # 直方图（可叠 KDE）
sns.boxplot(data=fig_data, x='MonthlyIncome', ax=ax1)                              # 箱线图
ax1.set_xlabel('Monthly Income')
ax1.set_xlim(0, 50000)
```

- seaborn 指定子图的参数是 **`ax`（单数）**，不是 `axes`。
- `bins='auto'` 按 `2×IQR/n^(1/3)` 估算组宽；数据有极端值时可能出警告，右偏数据应先对数化。
- 箱线图上的小圆点就是按 IQR 规则判定的离群点。
- 画图前先 `dropna()`，否则 seaborn 可能报错或静默忽略数据。

### 1.6 sklearn

> 与 statsmodels 的分工先钉死：**sklearn 交付预测**（`fit` → `predict_proba` → 打分），**statsmodels 交付推断**（系数、标准误、z 值、p 值、置信区间、伪 R²）。两者不互斥：要「为什么」去 1.7，要「分数好不好用」留在这里。

#### `roc_auc_score()`：一行算二分类 AUC

```python
from sklearn.metrics import roc_auc_score

# y_true: 0/1 标签；y_score: 分数（概率、原始列、任意单调分数都行）
auc = roc_auc_score(y, x)
```

内部走「排序 → 取遍每个不同取值当阈值 → 每档算一个 `(FPR, TPR)` → 梯形求面积」，**不需要你先排序、不需要归一化、不需要是概率**。

| 参数 / 返回 | 默认 | 说明 |
| --- | --- | --- |
| `y_true` | — | 必须两类都有；只有一类报 `ValueError` |
| `y_score` | — | 原始分数即可，量纲随便（次数、年龄、金额） |
| `sample_weight` | `None` | 给每行权重 |
| `max_fpr` | `None` | 给了就只积分 `[0, max_fpr]` 段的部分 AUC |
| `average` | `'macro'` | 二分类时被忽略，多分类才起作用 |
| `multi_class` | `'raise'` | 多分类才需要改；二分类保持默认 |
| `labels` | `None` | 多分类时指定参与计算的类别 |
| 返回 | — | `float`，0~1；`< 0.5` 表示方向反了 |

**本机实测**（Python 3.14.4 / sklearn 1.9.1 / numpy 2.5.4），400 行模拟数据、193 坏 + 207 好：

```python
rng = np.random.default_rng(42)
y = rng.integers(0, 2, 400)
x = rng.normal(0, 1, 400) + y * 0.8

roc_auc_score(y, x)      # 0.7029611274
```

**三个边界**：

| 边界 | 现象 | 处理 |
| --- | --- | --- |
| `y` 或 `x` 含 NaN | `ValueError: Input contains NaN` | 先 `dropna()`，且 `x`/`y` 必须同一批行 |
| `y` 只有一类 | `ValueError: Only one class present in y_true` | 子集抽样后先 `y.nunique()` 检查 |
| 传概率还是原始列 | 都行，AUC 只看排序 | 单变量直接把原始列丢进去 |

**记忆点**：`roc_auc_score` 不训练模型、不做检验，它只是一个**排序质量的积分器**；同一列数据换成 `mannwhitneyu` 的 `U/(n₁n₀)` 也是同一个数（对账见 2.17）。

### 1.7 statsmodels

> 与 sklearn 的分工先钉死：**sklearn 交付预测**（`fit` → `predict_proba` → AUC），**statsmodels 交付推断**（系数、标准误、z 值、p 值、置信区间、伪 R²）。同一份数据、同一个模型，两边的点估计可以完全一致（实测差 `6.8e-07`），差别在输出与默认正则化。

#### `sm.add_constant()`：给设计矩阵补一列常数项


```python
import statsmodels.api as sm

Xc = sm.add_constant(X)          # X: DataFrame，返回列数 +1 的新 DataFrame
```


**为什么必须手动加**：`sm.Logit(y, X)` 不像 sklearn 那样自动拟合截距。不传常数列，模型被强制穿过原点，**不报错，但所有系数含义都变了**。

| 参数 | 默认 | 作用 |
| --- | --- | --- |
| `has_constant` | `'skip'` | `'skip'` 已存在常数列就跳过；`'add'` 强制再加一列；`'raise'` 有常数列就报错 |
| `prepend` | `True` | 常数项放在第一列（`False` 放最后） |

**实测（statsmodels 0.15.0，本项目 149390 行）**

```python
X.shape                      # (149390, 4)
Xc = sm.add_constant(X)
Xc.shape                     # (149390, 5)
list(Xc.columns)             # ['const', 'RevolvingUtilizationOfUnsecuredLines', 'age', 'DebtRatio', 'NumberOfOpenCreditLinesAndLoans']
sm.add_constant(Xc).shape    # (149390, 5)   ← 幂等：已有 const 不会重复添加

arr = sm.add_constant(X.to_numpy())
type(arr).__name__, arr.shape    # ('ndarray', (149390, 5))  numpy 输入返回 ndarray，第一列全 1.0
```

**两个必记点**：

1. 常数项**永远在第一列**，所以 `res.params[0]` 是截距，`res.params[1:]` 才是特征系数——用 `.iloc` 切片时别错位。
2. 用 numpy 数组建模时 `params` 也是 ndarray（没有参数名），用 DataFrame 时是带索引的 Series，**要按名字取系数就传 DataFrame**。

**一句话记忆**：`add_constant` 只做一件事——补一列 1；但它决定了截距存不存在，`sm.Logit` 从不替你做。

#### `LogitResults.conf_int()`：参数的置信区间


```python
ci = res.conf_int(alpha=0.05)
```


| 参数 | 默认 | 作用 |
| --- | --- | --- |
| `alpha` | `0.05` | 显著性水平；95% 区间 |

**返回**：`DataFrame`，两列固定叫 `0` 和 `1`（下界 / 上界），行索引是参数名。

**实测**

```python
type(res.conf_int()).__name__            # 'DataFrame'
res.conf_int().loc['age'].round(4).tolist()      # [-0.035, -0.031]
```

**OR 的区间必须对两端都取 exp**，不能只对点估计取：

```python
or_ci = np.exp(res.conf_int())
# age 行：[0.9661, 0.9690]
# 全表见 2.15 的对照
```

**注意**：LR 用的是**正态（z）区间**，不是 t 区间——它建立在渐近正态上（《Credits_EDA_EDA统计原理.md》2.21 第九节）。样本小时区间会偏窄，别当精确区间读。

**一句话记忆**：`conf_int()` 给的是**系数尺度**的区间；要 OR 区间就整表 `np.exp`，两端一起变换。

#### `LogitResults.get_margeff()`：平均边际效应


```python
me = res.get_margeff(at='overall')
me.summary_frame()
```


**解决什么**：logit 的系数不是「x 加 1，p 加多少」，而是 log-odds 加多少。要跟业务口讲「年龄大一岁，违约概率降多少」，得换成边际效应。

| 参数 | 默认 | 作用 |
| --- | --- | --- |
| `at` | `'overall'` | `'overall'` 全样本平均；`'mean'` 在均值处求；`'median'` 中位数处 |
| `method` | `'dydx'` | 连续变量用导数；`'eydx'` / `'dyex'` 是弹性口径 |
| `dummy` | `False` | 为 `True` 时对 0/1 变量用**离散差**而不是导数 |

**实测（本项目全样本，`at='overall'`）**

```python
me.summary_frame().loc['age', 'dy/dx']     # -0.00203
# 读法：年龄每大 1 岁，违约概率平均下降 0.2 个百分点
```

```python
len(me.margeff)      # 4    ← 不含常数项
len(res.params)      # 5    ← 含常数项
```

**这是最容易错位的地方**：`me.margeff` 是数组，长度等于「非截距参数个数」，顺序与 `params[1:]` 对齐。要按名字取就用 `summary_frame()`，别用位置索引。

**一句话记忆**：系数讲的是 log-odds，`get_margeff` 讲的是概率；数组短一位，因为截距没有边际效应。

#### `sm.Logit()`：二分类模型对象，`.fit()` 才是估计


```python
res = sm.Logit(y, Xc).fit(disp=0)         # y: 0/1 序列；Xc: 已加常数的设计矩阵
```


**两段式**：`sm.Logit(y, Xc)` 只**声明**模型，`.fit()` 才真正做 MLE 迭代。和 sklearn 的 `LogisticRegression().fit(X, y)` 是一步到位不同。

**`.fit()` 的关键参数**

| 参数 | 默认 | 作用 |
| --- | --- | --- |
| `disp` | `True` | 是否打印每轮迭代；**批量跑必须设 `False`**，否则刷屏 |
| `method` | `'newton'` | 求解器：`'newton'`（二阶收敛，通常 5~10 步）、`'bfgs'`、`'lbfgs'`、`'nm'` |
| `maxiter` | `35` | 迭代上限；`converged: False` 时先调它 |
| `tol` | `1e-8` | 收敛阈值 |

**返回**：`BinaryResultsWrapper`，带 `params` / `bse` / `tvalues` / `pvalues` / `llf` / `llnull` / `prsquared` 等属性。

**实测（statsmodels 0.15.0，本项目 149390 行）**

```python
res = sm.Logit(y, Xc).fit(disp=0)
res.mle_retvals['converged']     # True
type(res).__name__               # 'BinaryResultsWrapper'
res.nobs                         # 149390
list(res.mle_retvals.keys())     # ['fopt', 'iterations', 'score', 'Hessian', 'warnflag', 'converged']
```

**三个必看边界**

| 情况 | 实测表现 |
| --- | --- |
| y 不是 0/1 | `ValueError: endog must be in the unit interval.` |
| exog 含 NaN | `MissingDataError: exog contains inf or nans` —— 自己先 `dropna()` |
| 完全分离 | 0.15 版**不抛异常**：`PerfectSeparationWarning` + `ConvergenceWarning`，系数跑到 47、标准误 999（见 2.15） |

**一句话记忆**：`sm.Logit` 只是声明，`.fit(disp=0)` 才是估计；先看 `mle_retvals['converged']`，再看系数。

#### `smf.logit()`：R 风格的公式接口


```python
import statsmodels.formula.api as smf

res = smf.logit('SeriousDlqin2yrs ~ age + DebtRatio', data=df).fit(disp=0)
```


**与 `sm.Logit` 的三点差别**

| | `sm.Logit(y, Xc)` | `smf.logit(公式, data=df)` |
| --- | --- | --- |
| 常数项 | **手动** `add_constant` | **自动**加，名字叫 `Intercept` |
| 参数名 | 原始列名 | 原始列名（截距叫 `Intercept`） |
| 类别变量 | 必须先编码成数值 | 写 `C(col)` 自动哑变量化 |

**同一模型的系数完全一致**（实测）

```python
sm.Logit 的 const        # -0.9521
smf.logit 的 Intercept   # -0.9521
# age 两处都是 -0.0330
```

**公式语法速查**

| 写法 | 含义 |
| --- | --- |
| `y ~ x1 + x2` | 两个主效应，自动含截距 |
| `y ~ x1 + x2 - 1` | 去掉截距 |
| `y ~ C(region)` | 把字符串列当类别，自动生成 k−1 个哑变量 |
| `y ~ x1 * x2` | 主效应 + 交互项 |
| `y ~ np.log(x1)` | 公式内可直接调 numpy 函数 |

**注意**：公式接口不做任何缺失处理，`data` 有 NaN 照样报 `MissingDataError`；`C()` 默认第一水平当基准，要全哑变量写 `C(col) - 1`。

**一句话记忆**：要截距自动、哑变量自动、和 R 的公式对照，用 `smf.logit`；要自己控制矩阵，用 `sm.Logit` + `add_constant`。

#### `LogitResults.params`：系数四件套（`.params` / `.bse` / `.tvalues` / `.pvalues`）


```python
pd.DataFrame({'coef': res.params, 'se': res.bse,
              'z': res.tvalues, 'p': res.pvalues}).round(4)
```


**四个属性的索引完全对齐**，可以直接拼表；`params` 是 `Series`（DataFrame 输入时带列名），不是数组。

**实测（本项目 5 个参数）**

| 参数 | coef | std err | z | P>\|z\| |
| --- | --- | --- | --- | --- |
| `const` | -0.9521 | 0.038 | -25.253 | 0.000 |
| `RevolvingUtilizationOfUnsecuredLines` | -5.888e-05 | 6.35e-05 | -0.928 | 0.354 |
| `age` | -0.0330 | 0.001 | -42.095 | 0.000 |
| `DebtRatio` | -1.609e-05 | 9.95e-06 | -1.617 | 0.106 |
| `NumberOfOpenCreditLinesAndLoans` | -0.0062 | 0.002 | -2.838 | 0.005 |

**系数 → OR**

```python
np.exp(res.params)       # OR 点估计
np.exp(res.conf_int())   # OR 95% 区间
```

`age`：OR = 0.9676，区间 [0.9661, 0.9690] → 年龄每大一岁，违约优势降 3.2%。

**三个必记点**：

1. `params` 是 **log-odds** 尺度，不是概率；`exp` 之后才是乘性解释，且只能解释为「优势比」。
2. `tvalues` 在 LR 里其实是 **z 值**（正态近似），别按 t 分布查表。
3. 报 OR 必须带区间；只有点估计等于把不确定性藏起来（2.19 第五节的坑）。

**一句话记忆**：`params` 是 log-odds、`exp` 才是 OR、`pvalues` 只回答「是不是 0」——三件事别混说。

#### `LogitResults.predict()`：算概率，不是算类别


```python
prob = res.predict(Xc)                    # 概率，Series（DataFrame 输入时保留索引）
lin  = res.model.predict(res.params, Xc, which='linear')   # 线性预测（log-odds）
```


**参数与返回值**

| 项 | 说明 |
| --- | --- |
| `exog` | 设计矩阵，**列数必须等于 `params` 的个数**；传 `None` 时回退到 `fit` 时用的那份矩阵 |
| 返回（`which='mean'`） | `P(y=1)`；DataFrame 输入返回带原索引的 `Series`，numpy 输入返回 `ndarray` |
| 返回（`which='linear'`） | log-odds，**ndarray**，不带索引 |

**注意签名**：结果对象的 `predict(exog)` 只收设计矩阵，**没有 `linear=` 参数**；要线性预测得走 `res.model.predict(..., which='linear')`。这是 0.15 版的实际签名（`(params, exog=None, which='mean', offset=None)`）。

##### `exog` 是「X + 常数项」，不是常数项

`Xc` 这个名字来自 **X + constant**，指补过一列 1 的**完整设计矩阵**；常数项只是它的一列：

| 对象 | 形状（本项目实测） | 内容 |
| --- | --- | --- |
| `X` | `(149390, 4)` | 4 个特征 |
| `Xc['const']` | `(149390,)` | 一列全 1，是 `Xc` 的**第 1 列** |
| `Xc` | `(149390, 5)` | `const` + 4 个特征 |
| `res.params` | `(5,)` | 索引与 `Xc` 列一一对应 |

内部只有两步：一次矩阵乘法，再套一次 sigmoid。所以列数必须严格对齐：

```python
z = Xc.to_numpy() @ res.params.to_numpy()          # (149390,5) @ (5,) → (149390,)
manual = 1 / (1 + np.exp(-z))
np.allclose(manual, res.predict(Xc).to_numpy())    # True
```

`const` 列存在的唯一理由，是给截距 β₀ 一个可承载的位置——矩阵乘法要求 \(w_0\) 也有自己的一列输入。

**实测**

```python
type(res.predict(Xc)).__name__                 # 'Series'
res.predict(Xc).head(3).round(4).tolist()      # [0.0747, 0.0915, 0.0982]
round(float(res.predict(Xc).min()), 6)         # 0.000212
round(float(res.predict(Xc).max()), 6)         # 0.161838
np.allclose(res.predict(), res.predict(Xc))    # True ← exog=None 回退到训练矩阵

lin = res.model.predict(res.params, Xc, which='linear')
round(float(lin.min()), 4), round(float(lin.max()), 4)     # (-8.457, -1.6446)
type(lin).__name__                             # 'ndarray'  ← 这里不返回 Series
```

概率与 log-odds 的关系就是 sigmoid，实测两者严格一致：

```python
np.allclose(prob, 1 / (1 + np.exp(-lin)))      # True
```

**接 AUC**：

```python
from sklearn.metrics import roc_auc_score
roc_auc_score(y, prob)                          # 0.6362（本项目四特征模型）
```

**换到测试集时**：`exog` 必须是「同一批列、同一顺序、同样带 `const`」的矩阵。

```python
Xte_c = sm.add_constant(Xte[X.columns], has_constant='add')   # 按训练集列序对齐，并强制补 const
prob_te = res.predict(Xte_c)
```

`has_constant='add'` 是保险写法：测试集某列若恰好是常数，默认的 `'skip'` 可能误判而跳过补列。

**五个坑**：

| 坑 | 实测表现 | 处理 |
| --- | --- | --- |
| 传 `X`（4 列） | `ValueError: shapes (149390,4) and (5,) not aligned: 4 (dim 1) != 5 (dim 0)` | 传 `Xc` |
| 只传 `Xc[['const']]` | `ValueError: shapes (149390,1) and (5,) not aligned: 1 (dim 1) != 5 (dim 0)` | 常数项不是模型输入，整张矩阵才是 |
| 列顺序与 `fit` 时不同 | 不报错，概率静默错位 | 用 `Xte[X.columns]` 对齐 |
| 测试集忘 `add_constant` | 同第一条维度错 | 训练集、测试集一起加 |
| 当成 0/1 类别用 | 返回值全是 (0,1) 之间的小数 | 阈值自己定（0.5 不是默认规则，信用场景看 KS 或业务成本） |

**一句话记忆**：`predict` 要的是「X + 常数项」的整张设计矩阵，`const` 只是它第 1 列；内部就是 `Xc @ params` 再 sigmoid，少一列立刻 `not aligned`。要 log-odds 走 `model.predict(..., which='linear')`。

#### `LogitResults.summary()`：结果表怎么读


```python
print(res.summary())
print(res.summary().tables[0].as_text())   # 只取标题 + 拟合优度块
print(res.summary().tables[1].as_text())   # 只取系数表
```


**实测：`summary()` 只有 2 个 tables**（0.15.0）

```python
len(res.summary().tables)      # 2
res.summary().tables[2]        # IndexError: list index out of range
```

`tables[0]` 是「标题 + 拟合优度」，`tables[1]` 是系数表——想单独取某一截就用这个索引，比 `print` 整块更好排版。

**tables[0] 关键行（实测值）**

| 行 | 实测 | 读法 |
| --- | --- | --- |
| `Method` | `MLE` | 极大似然，不是最小二乘 |
| `Pseudo R-squ.` | `0.02853` | McFadden 伪 R²，不是线性回归的 R² |
| `Log-Likelihood` | `-35673.` | 对数似然总和，负值正常 |
| `LL-Null` | `-36721.` | 只含截距模型的对数似然 |
| `LLR p-value` | `0.000` | 全体系数为 0 的似然比检验 |
| `converged` | `True` | 迭代已收敛 |

**伪 R² 可以自己复算**（与《Credits_EDA_EDA统计原理.md》2.21 第八节同一公式）：

```python
res.llf, res.llnull, res.prsquared     # -35673.25, -36721.04, 0.02853
1 - res.llf / res.llnull               # 0.02853
```

**tables[1] 五列**：`coef` / `std err` / `z` / `P>|z|` / `[0.025 0.975]`，与 `params` / `bse` / `tvalues` / `pvalues` / `conf_int()` 一一对应。

**注意**：伪 R² 不能按线性回归的 R² 读——0.0285 在信用风险里不算低，**判断模型好坏看 AUC / KS，不看伪 R²**（2.15）。

**一句话记忆**：`tables[0]` 看收敛与拟合、`tables[1]` 看系数与显著性；伪 R² 只用于比较嵌套模型。


## 二、重要功能实现

### 2.1 连续型变量的异常值检测：偏度 / Z-score / IQR / 对数化

```python
import numpy as np
from scipy import stats

# 偏度
skew_value = data[i].dropna().skew()          # pandas 方法
# stats.skew(...)                              # scipy 等价方法

# Z-score 标准化分数
z = stats.zscore(data[i].dropna())
small_outliers = (z < -3).sum()
large_outliers = (z > 3).sum()

# 四分位距
iqr = stats.iqr(data[i].dropna())
low_boundry  = data[i].dropna().quantile(0.25) - 1.5 * iqr
high_boundry = data[i].dropna().quantile(0.75) + 1.5 * iqr

# 对数化（右偏数据）
np.log1p(data[i].dropna())   # ln(1+x)，允许 0 值

# 等间距造数（造箱边界）
edges = np.linspace(0, n, K + 1)   # K+1 个端点 → K 个箱
```

### 2.2 用 scipy 做一次假设检验的通用流程

> 你的理解**大体对，但要补一刀**：scipy 有**两套入口**，不是所有检验都得先导入分布对象。

**两套入口**

| 路线              | 写法                           | 谁算统计量       | 谁给 p 值              | 典型函数                                                                         |
| ----------------- | ------------------------------ | ---------------- | ---------------------- | -------------------------------------------------------------------------------- |
| A 现成检验函数    | `chisquare(obs, f_exp=...)`  | 函数内部         | 函数内部（已封装分布） | `chisquare`、`chi2_contingency`、`ttest_ind`、`mannwhitneyu`、`levene` |
| B 分布对象 + 方法 | `chi2_dist.sf(stat, df=...)` | **你自己** | 分布对象的 `.sf`     | `chi2`、`t`、`f`、`norm`                                                 |

**结论**：不是"做检验必须先导入分布"，而是——

> **只要 p 值是由"你算出来的统计量"翻译出来的，就必须有一个分布对象来接这一棒。**

路线 A 的 `chisquare` 只是把这件事在内部做完了，所以你看不见 `import`。

**为什么本项目走路线 B**：`chisquare` 的分母固定为 `f_exp`（多项口径），而位置层筛查是超几何口径、分母要换成 `E(1−p)`，统计量只能自己算；算完只剩"翻译成 p 值"这一步，就得靠 `chi2_dist.sf`。notebook 里那句 `NameError: name 'chi2_dist' is not defined` 正是这么来的——写了路线 B 的第二步，漏了第一步的 `import`。

**A 与 B 是同一件事（实测）**

```python
from scipy import stats
from scipy.stats import chi2 as chi2_dist

# 卡方：函数给的结果 = 分布对象翻译的结果
c = stats.chisquare([8, 10, 12, 10], f_exp=[10, 10, 10, 10])
c.statistic, c.pvalue            # (0.8, 0.8494670333918255)
chi2_dist.sf(c.statistic, df=3)  # 0.8494670333918255   一模一样

# t 检验同理，双尾要乘 2
r = stats.ttest_ind(a, b)
r.pvalue                              # 0.0035960197800040477
2 * stats.t.sf(abs(r.statistic), r.df)  # 0.0035960197800040477
```

**通用五步**

1. **选检验**：先定"问什么"——拟合优度 / 独立性 / 两组均值差异 / 分布形状。
2. **拿统计量**：路线 A 直接调用；路线 B 自己按公式算。
3. **确认零分布 + 自由度**：卡方 `K−1`（估了参数再减）、独立性 `(r−1)(c−1)`、t 检验 `n−1` 或 Welch 近似。
4. **求 p 值**：`dist.sf(统计量, ...)`；双尾检验（t、z）要 `2 * dist.sf(abs(统计量), ...)`。
5. **报告**：统计量 + 自由度 + p 值 + 效应量，四件一起给，别只报 p。

**单尾还是双尾，看统计量有没有方向**

| 分布            | 取值范围               | p 值写法                       |
| --------------- | ---------------------- | ------------------------------ |
| `chi2`、`f` | 非负，越大越异常       | `dist.sf(stat, df)`          |
| `t`、`norm` | 有正有负，两头都算异常 | `2 * dist.sf(abs(stat), df)` |

**自由度怎么定（三个典型）**

| 检验         | 自由度                             |
| ------------ | ---------------------------------- |
| 卡方拟合优度 | `K − 1 − 从数据里估的参数个数` |
| 卡方独立性   | `(行数 − 1) × (列数 − 1)`     |
| 单样本 t     | `n − 1`                         |

**常见报错 → 病因**

| 报错 / 现象                                                        | 病因                                                                               |
| ------------------------------------------------------------------ | ---------------------------------------------------------------------------------- |
| `NameError: name 'chi2_dist' is not defined`                     | 路线 B 只写了 `.sf`，没写 `from scipy.stats import chi2 as chi2_dist`          |
| `ValueError: ... sum of the observed frequencies must agree ...` | `chisquare` 的 `Σf_exp ≠ Σf_obs`                                            |
| p 值恒为 1.0 或恒为 0.0                                            | 统计量口径或分母错了（本项目两种都踩过：分母用 `E` 恒为 1，用 `obs*p` 恒为 0） |

**本项目的三处落点**

| 场景                           | 路线            | 入口                                       |
| ------------------------------ | --------------- | ------------------------------------------ |
| 位置层筛查（步骤 5）           | B（分母要修正） | `chi2_dist.sf(np.sum(z ** 2), df=K - 1)` |
| 两列缺失是否同时发生（步骤 7） | A               | `chi2_contingency(pd.crosstab(...))`     |
| 分类型特征 vs 目标（步骤 8）   | A               | 同上                                       |

**一句话记忆**：**函数负责算统计量，分布对象负责把统计量翻译成 p 值；两条路选一条，别写了 `.sf` 却忘了 `import`。**

### 2.3 缺失结构可视化：热力图 + 交叉表

#### 热力图是什么

- **本质**：把二维矩阵的每个数值映射成一种颜色，画成一格一格的"色块表"，类似 Excel 的「条件格式 → 色阶」。
- **它不计算统计量、也不推断分布**：你喂给它什么矩阵，它就画什么。所以在缺失分析里，必须先 `isna()`，得到 0/1 矩阵（1 = 缺失）。
- **坐标轴含义**：x 轴 = 列（特征），y 轴 = 行（样本），每个小格 = 一个样本在一个特征上的状态。

示意（■ = 缺失，· = 有值）：

|        | 收入 | 负债率 | 年龄 | 抚养人数 |
| ------ | ---- | ------ | ---- | -------- |
| 样本 1 | ·   | ·     | ·   | ·       |
| 样本 2 | ■   | ·     | ·   | ·       |
| 样本 3 | ■   | ·     | ·   | ■       |
| 样本 4 | ·   | ·     | ·   | ·       |

- **竖着看**：收入那一列 ■ 多 → 该特征缺失率高；
- **横着看**：样本 3 一行两个 ■ → 这条记录多个字段同时缺失；
- **成块看**：■ 集中在连续的一段行 → 可能与采集批次、数据来源有关。

#### 四种典型形状怎么读

| 形状                          | 含义                   | 下一步动作                           |
| ----------------------------- | ---------------------- | ------------------------------------ |
| 竖条：某列整列偏深            | 该特征缺失率高         | 结合业务判断保留 / 删列 / 加缺失指示 |
| 横条：某行多个深格            | 该样本多字段缺失       | 评估是否整行删除                     |
| 方块 / 条带：深色集中在连续行 | 缺失与行顺序或批次相关 | 追查数据来源，不能当随机缺失         |
| 均匀麻点                      | 近似随机散布           | 倾向 MCAR，可考虑简单填充            |

#### 代码逐段拆解

**① `train_set.sample(2000, random_state=42)`**

```python
train_set.sample(2000, random_state=42)
```

- `sample(n)`：随机抽 `n` 行，默认**无放回**（`replace=False`）。
- `random_state=42`：固定随机种子，保证每次抽到同一批行，图和结论可复现。
- 为什么要抽样：149,391 × 11 ≈ 164 万个格子，全画既慢又糊；2,000 行已足够看出结构。
- **重要副作用**：`sample()` 会打乱行顺序。所以这张图**不能**用来判断"缺失是否集中在某段连续行"——那个问题要用《Credits_EDA_EDA知识框架.md》1.4 的 5.3 位置层筛查（行号分箱 + 置换检验，数学依据见《Credits_EDA_EDA统计原理.md》2.1）。如果想看嵌套结构，可以先抽样再按某列是否缺失排序：

```python
view = train_set.sample(2000, random_state=42).copy()
view = view.sort_values(view['MonthlyIncome'].isna(), ascending=False)  # 缺失行排到顶部
sns.heatmap(view.isna(), cbar=False, cmap='Blues')
```

**② `.isna()`**

```python
train_set.sample(2000, random_state=42).isna()
```

- 逐元素判断是否缺失，返回**同形状的布尔 DataFrame**（2,000 × 11 = 22,000 个格子 → 22,000 个 True/False）。
- 认定为缺失：`NaN`、`None`、`pd.NA`、`NaT`。
- 不认定为缺失：空字符串 `''`、字符串 `'NaN'`、数值 `0`。
- 别名 `isnull()`，两者完全等价。

**③ `sns.heatmap(...)` 的常用参数**

| 参数                | 本例取值       | 作用                              | 本项目建议                              |
| ------------------- | -------------- | --------------------------------- | --------------------------------------- |
| `data`            | `...isna()`  | 必须是**二维**数值/布尔矩阵 | 传 Series（一维）会报错                 |
| `cbar`            | `False`      | 关掉右侧色条                      | 0/1 矩阵不需要图例，颜色含义写进图注    |
| `cmap`            | `'Blues'`    | 配色方案                          | 0 → 浅，1 → 深；`Blues_r` 则反过来  |
| `vmin` / `vmax` | 未写           | 固定色阶范围                      | 0/1 矩阵可写 `vmin=0, vmax=1`         |
| `annot`           | 默认 `False` | 在格子里写数值                    | 大矩阵别开，会糊                        |
| `yticklabels`     | 未写           | y 轴刻度标签                      | 2000 行时建议设 `False`，否则挤成一团 |
| `ax`              | 未写           | 指定画到哪个子图                  | 配合 `plt.subplots` 使用              |

- **常见报错**：直接传原始数据（含字符串列）→ `could not convert string to float`。热力图只认数值矩阵，所以必须先 `isna()` 或转成数值。
- **配色方向必须确认**：`Blues` 是"数值越大颜色越深"，所以缺失（1）是深色；换成 `Blues_r` 就相反。读图前先拿一个小矩阵试一下，比猜可靠。

**④ `pd.crosstab(...)`：列联表**

```python
pd.crosstab(train_set['MonthlyIncome'].isna(),
            train_set['NumberOfDependents'].isna(),
            normalize='all')
```

- **作用**：统计两个分类变量每种组合出现了多少次——"你缺我也缺"的计数表。
- 本例两个输入都是布尔 Series，结果是 2×2 表：
  - 行索引 = `MonthlyIncome` 是否缺失（`False` / `True`）
  - 列名 = `NumberOfDependents` 是否缺失（`False` / `True`）
  - 单元格 = 同时满足两者的行数（或占比）

`normalize` 三种口径，含义完全不同：

| 取值          | 分母         | 得到什么                                   | 典型用途                               |
| ------------- | ------------ | ------------------------------------------ | -------------------------------------- |
| 不写（默认）  | 无           | **计数**                             | 看绝对量                               |
| `'all'`     | 总行数       | 每种组合占总样本的比例，所有格子加起来 = 1 | 画"缺失结构全景"                       |
| `'index'`   | 每一行的合计 | 条件概率 P(列 \| 行)                       | 问"收入缺失的人里，有多少也缺抚养人数" |
| `'columns'` | 每一列的合计 | 条件概率 P(行 \| 列)                       | 反方向提问                             |

- **实际输出**（训练集 149,391 行，`normalize='all'`）：

| 收入缺失 | 抚养缺失 = False | 抚养缺失 = True |
| -------- | ---------------- | --------------- |
| False    | 0.8044           | 0.0000          |
| True     | 0.1700           | 0.0256          |

翻译：80.44% 两个字段都完整；17.00% 只缺收入；**2.56% 两个都缺；0% 只缺抚养人数**。

- 由此得到一个强结论：**`NumberOfDependents` 的缺失完全嵌套在 `MonthlyIncome` 的缺失里**。
  - 收入缺失时，抚养也缺失：3,828 / 29,221 = **13.1%**
  - 收入完整时，抚养缺失：**0%**
- 说明两者不是独立缺失事件，更像同一个"填写环节"被一起漏掉。到步骤 7 填充 `NumberOfDependents` 时，可以把"收入是否缺失"作为分组依据；两个缺失指示列会相关，但不是完全共线（只有 13.1% 的收入缺失者同时缺抚养人数）。
- **使用边界**：`crosstab` 只适合**低基数**变量（布尔、类别）。拿连续变量直接做，会生成几千 × 几千的表，既慢又没法读。

**⑤ `print(...)`**

- notebook 里如果 `crosstab` 是单元格最后一行，会渲染成带样式的 HTML 表；套上 `print()` 输出的是纯文本，靠 pandas 的文本格式对齐。
- 想保留表格样式：去掉 `print`，直接写 `pd.crosstab(...)`；想当普通文本记录：保留 `print`。

#### 工具选择对照

| 想看什么                   | 用什么                                             | 备注                     |
| -------------------------- | -------------------------------------------------- | ------------------------ |
| 哪些列缺失多、是否成块     | `sns.heatmap(df.isna())`                         | 先抽样；行顺序会被打乱   |
| 两列缺失是否共现、谁包含谁 | `pd.crosstab(a.isna(), b.isna(), normalize=...)` | 只适合低基数变量         |
| 多列缺失两两相关           | `df[cols].isna().astype(int).corr()`             | 列多时快速筛查           |
| 每列缺失率排序             | `df.isna().mean().sort_values()`                 | 最快的第一步             |
| 专业缺失矩阵图             | `missingno.msno.matrix(df)`                      | 需额外安装，当前环境没有 |

#### 三个常见误区

1. **把热力图当统计图**：它只呈现"哪里缺"，不回答"为什么缺"。因果要靠 `groupby`、`crosstab` 和业务判断。
2. **抽样后看行顺序**：`sample()` 已打乱行，横条或方块不能解读为批次效应。（详见 3.8）
3. **`normalize` 口径混用**：`'all'` 的分母是总样本，`'index'` 的分母是行合计；同一张表换口径，数字含义完全不同。

---

### 2.4 缺失位置图：三种画法与自动选型

#### 选型判据（先修正一个常见说法）

常见说法是：「数据量大、缺失比例高 → 用分箱柱状图」。

方向对，但**判据不精确**。真正起决定作用的是「**每个横向 pt 上要挤多少个事件**」：

```
事件密度 ρ = 缺失行数 ÷ 子图宽度（pt）
有效重叠层数 ≈ ρ × 单根痕迹的宽度（pt）
可读条件：有效重叠层数 ≲ 10 ~ 20（并配低 alpha）
```

数据总量只在**另一个问题**上起作用：想「精确到某一行」时，需要 `图宽(pt) ≥ 行数`。15 万行压在 300 pt 上，1 pt 就是 490 行，物理上不可能逐行分辨。

反例（说明为什么不能只看总量）：

| 场景 | 总行数  | 缺失率 | 缺失行数 | 300 pt 宽下的 ρ | 该用       |
| ---- | ------- | ------ | -------- | ---------------- | ---------- |
| A    | 100,000 | 0.1%   | 100      | 0.3              | 散点完全够 |
| B    | 10,000  | 30%    | 3,000    | 10               | eventplot  |

B 的总行数只有 A 的十分之一，却更需要细线。**起决定作用的是缺失行数（事件个数），不是总行数。**

#### 三种画法对比

|                  | 缺失散点图                                     | eventplot               | 分箱柱状图                     |
| ---------------- | ---------------------------------------------- | ----------------------- | ------------------------------ |
| 代码             | `scatter(miss_pos, np.zeros_like(miss_pos))` | `eventplot(miss_pos)` | `hist(miss_pos, bins=N)`     |
| 密度用什么编码   | 颜色深浅（二维圆形面积）                       | 颜色深浅（一维细线）    | **柱子高度（第三维度）** |
| 单根最小可见宽度 | 约 1.5 ~ 2 pt（圆点）                          | 0.1 ~ 1 pt（线）        | 无（一箱 = 一段）              |
| 可承载的事件量   | **最少**                                 | 中                      | **无上限**               |
| 能否定位到具体行 | 需极宽画布，实际很难                           | 需较宽画布，比散点强    | 不能，只能到「段」             |
| 语义是否自解释   | 否（要解释 y 恒为 0）                          | 是                      | 是                             |
| 适合回答的问题   | 零散、少量缺失落在哪                           | 中等密度缺失的疏密      | 大样本是否成段聚集             |

三者容量排序：**散点 < eventplot < 分箱**。原因很直接：圆点的最小直径比细线大 5 ~ 10 倍；而柱高是连续坐标，颜色是 0 ~ 1 的饱和通道。

#### 容量对照（子图宽 300 ~ 350 pt，1 pt ≈ 450 ~ 500 行）

| 缺失行数      | ρ（事件 / pt） | 推荐画法      | 参数起点                       |
| ------------- | --------------- | ------------- | ------------------------------ |
| < 1,000       | < 3             | 散点          | `s=4~10, alpha=0.3`          |
| 1,000 ~ 5,000 | 3 ~ 15          | `eventplot` | `linewidths=0.5, alpha=0.15` |
| > 5,000       | > 15            | 分箱柱状图    | `bins=300~500`               |

代入本项目（`train_set` 149,391 行，子图约 304 pt）：

| 变量                   | 缺失行数         | ρ      | 结论               |
| ---------------------- | ---------------- | ------- | ------------------ |
| `NumberOfDependents` | 3,828（2.56%）   | ≈ 12.6 | `eventplot` 够用 |
| `MonthlyIncome`      | 29,221（19.56%） | ≈ 96   | 必须分箱           |

#### 为什么分箱没有上限

- 散点 / eventplot：密度 → **颜色**。颜色只有 0 ~ 1 一个通道，叠 10 ~ 20 次就到顶，之后「缺 100 个」和「缺 1,000 个」是同一个颜色。
- 分箱柱状图：密度 → **柱子高度**。高度是连续坐标轴，可以一直长，永远不会饱和。

一句话：**颜色会饱和，高度不会。**

---

#### 合起来用：一个自动选型的函数

```python
def missing_position(data, col, bins=400, crowd=5000):
    pos = np.where(data[col].isna())[0]
    fig, ax = plt.subplots(figsize=(14, 2))

    if len(pos) <= crowd:                      # 事件不多 → 一根一根画
        ax.eventplot(pos, lineoffsets=0, linelengths=0.8,
                     linewidths=0.5, alpha=0.15)
        ax.set_yticks([])
        ax.set_title(f'{col}：eventplot（{len(pos):,} 个缺失）')
    else:                                      # 事件太多 → 分箱，改用高度编码
        ax.hist(pos, bins=bins, color='#1f77b4')
        ax.set_title(f'{col}：分箱直方图（每段 ≈ {len(data) // bins} 行）')

    ax.set_xlim(0, len(data))
    ax.set_xlabel('行号')
    plt.tight_layout()
    plt.show()

missing_position(train_set, 'NumberOfDependents')   # 3,828 → eventplot
missing_position(train_set, 'MonthlyIncome')        # 29,221 → 分箱
```

`crowd=5000` 的来源：5,000 ÷ 300 pt ≈ 17 事件/pt，再乘 0.5 pt 线宽 ≈ 8.5 层重叠，刚好还在「低 alpha 能分开」的范围内。

#### 怎么读分箱图

| 现象             | 含义                                                      |
| ---------------- | --------------------------------------------------------- |
| 柱子高度基本一样 | 缺失近似均匀散布，无批次效应                              |
| 某几根特别高     | 该段集中缺失，可能存在批次 / 录入阶段差异，需回查数据来源 |
| 有一段整段为 0   | 该区间无缺失，可能是不同来源数据的拼接块                  |

---

### 2.5 用差分做游程计数

```python
mask = data[col].isnull()              # ① 判空，得到带原索引的 bool Series
M = mask.to_numpy().astype(np.int8)    # ② 转纯位置数组，索引从此不参与
                                       # ③ 转 int8，拿到带方向的 +1/-1
d = np.diff(M)                         # ④ 相邻差分，长度 n-1，对应 n-1 个缝隙
R = 1 + np.count_nonzero(d)            # ⑤ 数非零得断点数，加 1 得段数
```

跑一遍（实测）：

```text
M        = [0 1 1 0 0 0 1 0]
d        = [ 1  0 -1  0  0  1 -1]
非零个数  = 4
R        = 1 + 4 = 5
```

### 2.6 把 print 报表改造成 DataFrame

适用场景：批量分析需要输出多个特征的结论时。

基本套路：

1. 循环外建一个空列表 `records = []`。
2. 每个特征算完后，把结果组装成字典 `append` 进去。
3. 循环结束后 `return pd.DataFrame(records)`。
4. 公共计算（如 `skew_value`）提到分支之前，只算一次。

好处：可排序、可筛选、可导出 Excel/CSV、可直接引用到论文表格，且不会刷屏触发输出截断。

注意：改成表格后，原来"某特征无极端值"这类文字提示会消失，需通过计数为 0 来体现，属于表达形式变化。

---

### 2.7 连续列分箱频数柱状图：`pd.cut` + `value_counts` + `plot.bar`

**要解决什么问题**：连续变量量纲跨度大（常见长尾），需要一张**边界自己定、频数表还能留下来复用**的分布图。做法固定为四步：定边界 → 分箱 → 计数 → 画柱并在柱顶标数字。

**四步链条**

| 步 | 代码 | 产出 |
| --- | --- | --- |
| ① 分箱 | `bin_data = pd.cut(x, bins=edges, right=False)` | 每行一个箱标签（category） |
| ② 计数 | `counts = bin_data.value_counts().sort_index()` | 索引 = 箱、值 = 频数（**空箱保留**） |
| ③ 画柱 | `counts.plot.bar(ax=ax, ...)` | 一箱一根柱 |
| ④ 标注 | `ax.bar_label(ax.containers[0], ...)` | 柱顶数字 / 占比 |

**通用函数**

```python
def bin_bar_chart(data, col_name, edges, right=False, logy=False):
    bin_data = pd.cut(data[col_name], bins=edges, right=right)   # ① 连续值 → 箱标签
    counts = bin_data.value_counts().sort_index()                # ② 箱标签 → 有序频数
    share = counts / counts.sum()

    fig, ax = plt.subplots(figsize=(10, 4))
    counts.plot.bar(ax=ax, color='#1f77b4', width=0.8, rot=45, logy=logy,
                    xlabel='箱区间', ylabel='样本数',
                    title=f'{col_name}：分箱频数（有效样本 {counts.sum():,}）')
    ax.bar_label(ax.containers[0],
                 labels=[f'{v:,}（{s:.1%}）' for v, s in zip(counts, share)],
                 padding=2, fontsize=8)
    plt.tight_layout()
    plt.show()
    return counts

# 长尾数据建议 logy=True，否则小箱的柱会被压成一条线
```

**画法怎么选**

| 工具 | 输入 | 谁定箱边界 | 适合 |
| --- | --- | --- | --- |
| `pd.cut` + `value_counts` + `plot.bar` | 原始列 | **你** | 边界要固定、频数表要复用给测试集 |
| `ax.hist` | 原始列 | 你（`bins`）/ matplotlib | 只看形状，不要频数表 |
| `np.histogram` | 原始列 | 你 | 只要数字，不画图 |
| `sns.countplot` | **原始观测**（或分箱后的 Categorical） | 你分箱、seaborn 计数 | 类别列、目标变量分布 |
| `sns.histplot` | 原始列 | seaborn | 要 KDE 或更顺眼的分布图 |

**边界条件（本机实测）**

| 情况 | 表现 |
| --- | --- |
| 某箱 0 条 | `value_counts()` 仍保留该箱；`plot.bar` 画 4 根柱、其中 1 根高度 0 |
| `right=True`（默认） | 等于左端点的值变 `NaN`，第一箱凭空少一批 |
| `edges` 含 `np.inf` | `pd.cut` 与 `plot.bar` 都正常（6 个箱 6 根柱）；`ax.hist` 频数算得对，但报 `RuntimeWarning: invalid value encountered in multiply`，最后一根柱宽为 `inf`（实测 patch 宽度） |
| 索引没排序 | 柱子按索引原顺序排，不是按区间大小 |
| 列里有缺失 | `pd.cut` 给 `NaN`，`value_counts` 默认丢掉，图上看不出缺失 |
| 频数跨度极大 | 线性轴下方小箱不可见，加 `logy=True` 或另画占比 |

**一句话**：**边界自己定 → `cut` 打标签 → `value_counts` 数数 → `plot.bar` 摆柱子**；四步里只有第一步需要业务判断，后三步是固定写法。

---

### 2.8 缺失 × 异常 2×2 检验：两列 → 列联表 → 卡方 + 比例

**解决什么问题**：给定「一列有缺失的变量」和「一列为 0/1 的异常标记」，一次拿到三样东西——2×2 列联表、两组各自的缺失率及差值、可直接交给 `chi2_contingency` 的表。

**由哪几个函数拼成**

| 步骤 | 函数 | 作用 |
| --- | --- | --- |
| 1 | `Series.to_numpy()` | 按位置取数，绕开原索引（重复索引会让 `crosstab` 直接报错，见 3.21） |
| 2 | `DataFrame.notna()` | 排除 flag 为空的行（哨兵值不能当 0） |
| 3 | `Series.isin([0, 1])` | 校验第二列确实是 0/1 标记 |
| 4 | `pd.crosstab()` | 生成计数表 |
| 5 | `DataFrame.reindex(fill_value=0)` | 固定成 2×2，防止某类无样本时退化成 1×2 |
| 6 | `chi2_contingency()` | 独立性检验，返回统计量 / p / df / 期望频数 |
| 7 | 列合计做分母 | 算两组缺失率与差值 |

```python
def missing_flag_table(a, b):
    df = pd.DataFrame({'a': a.to_numpy(), 'b': b.to_numpy()})
    df = df[df['b'].notna()].copy()
    df = df[df['b'].isin([0, 1])]

    tab = pd.crosstab(df['a'].isna(), df['b'])
    tab = tab.reindex(index=[True, False], columns=[1, 0], fill_value=0)
    tab.index = ['缺失', '不缺失']
    tab.columns = ['异常', '不异常']

    if (tab.values.sum(axis=0) == 0).any() or (tab.values.sum(axis=1) == 0).any():
        raise ValueError('列联表存在全 0 的行或列，无法做卡方检验')

    # 分母是各组总人数（列合计），不是全局总缺失数
    p1 = tab.loc['缺失', '异常'] / tab['异常'].sum()
    p0 = tab.loc['缺失', '不异常'] / tab['不异常'].sum()
    print(f'异常组缺失率   = {p1:.2%}')
    print(f'非异常组缺失率 = {p0:.2%}')
    print(f'比例差值       = {p1 - p0:+.2%}')
    return tab
```

**选型与边界条件**

| 情况 | 处理 |
| --- | --- |
| `a` 其实没有缺失 | 整行「缺失」全 0，函数会报错——说明配错对了：`a` 必须是有缺失的那一列 |
| `b` 含 `NaN` | 自动排除，不归入 0 组 |
| `b` 不是 0/1 | `isin` 校验后剩余空表，`crosstab` 退化成空——先检查列的来源 |
| 2×2 且期望频数 < 5 | 换 `fisher_exact`（见 1.4 `chi2_contingency`） |
| 想要行内比例 | 直接 `tab.div(tab.sum(axis=1), axis=1)`，或 `crosstab(..., normalize='index')` |

**一句话**：**先按位置对齐 → 排除 flag 为空 → crosstab → 固定 2×2 → 卡方；比例的分母永远是各组的列合计，不是总缺失数。**

---

### 2.9 缺失机制的模型检验：其余特征 → logistic 回归 → AUC

**解决什么问题**：判断"某一列的缺失能不能被其他变量解释"（变量层的 MAR 证据）。逐列做 t 检验会碰上多重比较，改用一次联合建模更稳。

**由哪些函数拼成**：`isna()` + `astype(int)` 造 0/1 标签 → `drop(columns=...)` 去掉被检验列 → `fillna(中位数)` 让模型能跑 → `LogisticRegression(max_iter=1000)` → `predict_proba` → `roc_auc_score`。辅助可用 `mannwhitneyu`（连续）或 `chi2_contingency`（类别）。

**为什么这一步用 sklearn 而不是 statsmodels**：它只问「能不能预测」，只需要 AUC 一个数，不需要标准误和 p 值；`LogisticRegression` 还能直接进 Pipeline、自带 L2 抑制过拟合。**要看「哪几列真的显著」，换 `sm.Logit`，完整写法见 2.15。**

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

y = df[col].isna().astype(int)                          # 1 = 缺失
X = df.drop(columns=[col]).fillna(df.median())          # 其余列临时填补，只为让模型能跑

clf = LogisticRegression(max_iter=1000).fit(X, y)
auc = roc_auc_score(y, clf.predict_proba(X)[:, 1])
print('AUC =', auc)                                     # ≈0.5 无证据；>0.55 有 MAR 迹象
```

**选型与边界条件**

| 情况 | 处理 |
| --- | --- |
| `AUC ≈ 0.5` | 所有变量都解释不了缺失 → 变量层无证据 |
| `AUC > 0.55` | 存在 MAR 迹象；`clf.coef_` 只有方向与相对大小，要 p 值换 `sm.Logit`（2.15） |
| 想区分 MAR / MNAR | 做不到：模型只能证明"可被观测变量解释"，MNAR 需要目标层或外部信息 |
| 填补用的中位数 | 只用训练集算；且这个填充值只服务本次检验，不能拿去当后续填充结果 |
| 输出是 ndarray | `X` 若含类别列需先编码；AUC 不受类别不平衡影响，准确率会骗人 |
| 单变量补充 | `mannwhitneyu` / `chi2_contingency` 只做旁证，不单独下结论 |

**一句话**：**AUC 回答的是"缺失这件事能不能被其他列预测"，不是"缺失该怎么填"。**

---

### 2.10 基线冻结与视图复现：`copy()` + `to_pickle()` + 指纹校验

**解决什么问题**：后续所有分析视图都必须能从同一份基线复现，且任何操作不能改到原件。

**由哪些函数拼成**：`copy()` 冻结副本 → `to_pickle()` 落盘 → `pd.util.hash_pandas_object()` 求和当指纹 → `assert` 校验两次构造结果一致。

```python
base = df.copy()                  # 不能写 base = df：那只是别名，两个名字指向同一个对象
base.to_pickle('data/EDA_base.pkl')

def fingerprint(x):
    return int(pd.util.hash_pandas_object(x, index=True).sum())

v1 = build_view(base)             # 造视图的函数：内部先 copy，再加 0/1 标记列
v2 = build_view(base)
assert fingerprint(v1) == fingerprint(v2)
```

**选型与边界条件**

| 情况 | 处理 |
| --- | --- |
| `base = df` | 只是起别名，改 `base` 会连 `df` 一起改，必须 `.copy()` |
| 落盘格式 | `pickle` 无额外依赖但跨 pandas 版本可能读不了；长期存档用 `parquet` / `csv` |
| 指纹不一致 | 先查列顺序、dtype 是否变过，再查 `base` 是否被污染 |
| 视图里有抽样 | 必须固定 `random_state`，否则指纹永远对不上 |
| 指纹能证明什么 | 只能证明"两次结果一样"，不能证明"逻辑正确" |
| 行数 / 缺失数 | 指纹之外再登记 `shape`、`isna().sum()`，出问题时好定位 |

**一句话**：**冻结靠 `copy`，复现靠函数，校验靠指纹——三者缺一，视图就只是"上次跑出来的那张表"。**

---

### 2.11 训练集 fit、测试集 transform：`SimpleImputer`

**解决什么问题**：填补参数（中位数、众数）属于"学出来的东西"，只能从训练集学，否则测试集信息泄漏、AUC 虚高。

**由哪些函数拼成**：`SimpleImputer(strategy='median')` → `fit(X_train)` → `transform(X_train)` / `transform(X_test)`。

```python
from sklearn.impute import SimpleImputer

imp = SimpleImputer(strategy='median').fit(X_train)   # 只用训练集学参数
X_train_imp = imp.transform(X_train)
X_test_imp = imp.transform(X_test)                    # 测试集只应用，不重新学
```

**选型与边界条件**

| 情况 | 处理 |
| --- | --- |
| 先 `fit` 测试集再 `transform` | 等于让测试集参与训练，属于流程泄漏 |
| `strategy` 选择 | 长尾连续列用 `median`；类别列用 `most_frequent` 或单独编码 |
| 返回类型 | 输出 `ndarray`，列名会丢；需要保列名时套 `pd.DataFrame(..., columns=X_train.columns)` |
| 想保留"缺失"信息 | `add_indicator=True` 会自动生成缺失指示列 |
| 训练集某列全空 | `median` 会得到 `NaN`，先查该列是否可保留 |
| 与步骤 9 的分工 | 这里只讲"怎么在不泄漏的前提下填"，填什么策略由缺失机制决定 |

**一句话**：**`fit` 只碰训练集，`transform` 才碰测试集；顺序反了，后面所有指标都不可信。**

---

### 2.12 尾部断档扫描：`gap_scan()`

**解决什么问题**：找编码型伪值（如用 `96` / `98` 代替"未填"）的"断档"证据——最大几个取值离 99 分位有多远、是否集中在少数几个值上。

**由哪些函数拼成**：`dropna()` → `quantile(0.99)` 拿主体上界 → `value_counts().sort_index().tail(top)` 取尾部取值 → 算"是 q99 的几倍"拼表。

```python
def gap_scan(s, top=3):
    """尾部断档扫描：最大的几个取值 vs 99 分位"""
    s = s.dropna()
    q99 = s.quantile(0.99)
    tail = s.value_counts().sort_index().tail(top)
    return pd.DataFrame({
        '取值': tail.index,
        '计数': tail.values,
        '是99分位的倍数': (tail.index / q99).round(1),
    })
```

**选型与边界条件**

| 情况 | 处理 |
| --- | --- |
| 适用变量 | 只有"有硬业务上限的计数型"值得查；比率、金额天然无上限，设不了哨兵码 |
| 倍数怎么看 | 倍数 > 3 且集中在少数几个值 → 疑似；倍数小不代表没有，可能是 q99 被尾部抬高 |
| 只有断档够不够 | 不够。要"业务上不可能 + 断档 + 聚集"三证齐，缺一条只能标记、不能转换 |
| 交叉验证 | 多个同类列（如三个逾期次数）若同一批行同时命中同一编码，更像编码而不是真实值 |
| `top` 取值 | 先 `value_counts()` 看尾部有几个异常取值，再决定 `top`；取值很多时不要盲目加大 |

**一句话**：**断档扫描是"发现线索"，不是"判定哨兵"——判据还得靠业务不可能与聚集性。**

---

### 2.13 判断多列是否逐行一致：`isna()` + `nunique(axis=1)` + `eq()` + `all()`

**要解决什么问题**：判断若干列在**每一行**上取值是否完全一致（例如多列缺失掩码是否指向同一批行）。常见误区是只比较各列的合计——**合计数相等是必要条件，不是充分条件**：A 列缺前 100 行、B 列缺后 100 行，两列都缺 100 个，但一行都不重合。

**由哪几个函数拼成**：

```python
miss = df[cols].isna()                       # 每列一个布尔掩码
n = miss.nunique(axis=1, dropna=False)       # 按行数「这一行有几种取值」
same = n.eq(1).all()                         # 每行只有一种取值，且所有行都成立
```

| 环节 | 作用 | 省掉会怎样 |
| --- | --- | --- |
| `isna()` | 把「是不是缺失」变成可比较的布尔 | 直接比原值会被不同取值干扰 |
| `nunique(axis=1)` | 逐行计数 | 写成默认 `axis=0` 就变成「每列有几种取值」，问的是另一件事 |
| `eq(1)` | 把计数变成「这一行是否一致」 | 留下的是计数，不是判断 |
| `all()` | 把逐行结果压成单个布尔 | 留下长度等于行数的 Series，放进 `if` 会报错（见 3.24） |

**本机实测**（Python 3.14.4 / pandas 3.0.6 / numpy 2.5.4），3 行 × 3 列、第 2 行不同步：

```python
import pandas as pd

miss = pd.DataFrame({
    'A': [True,  True,  False],
    'B': [True,  True,  False],
    'C': [True,  False, False],
})
n = miss.nunique(axis=1, dropna=False)   # [1, 2, 1]
n.eq(1)                                  # [True, False, True]
n.eq(1).all()                            # False
n.eq(1).sum()                            # 2：一致的行数
miss.sum(axis=1).value_counts().sort_index()   # {0: 1, 2: 1, 3: 1}
```

**怎么选型 / 边界**：

| 写法 | 适用 | 说明 |
| --- | --- | --- |
| `miss.nunique(axis=1, dropna=False).eq(1).all()` | 通用 | 取值不限于布尔；`dropna=False` 才把 NaN 算成一类 |
| `miss.sum(axis=1).isin([0, len(cols)]).all()` | 只有 0/1 的布尔掩码 | 最短；行和出现 `1` 或 `N-1` 就说明不同步 |
| `miss.eq(miss.iloc[:, 0], axis=0).all().all()` | 想显式和第 1 列比 | DataFrame 要两次 `.all()`，`axis=0` 容易记反 |

- 列数为 1 时恒为 `True`，先确认 `len(cols) >= 2`；
- 空 DataFrame 时 `.all()` 返回 `True`（见 `all()` 条），先查 `.empty`；
- 含 NaN 时 `nunique` 必须带 `dropna=False`，否则缺失被忽略、结果偏乐观。

---

### 2.14 缺失列之间的嵌套检查：2×2 中文合计表 + 两向条件概率

**解决什么问题**：给定两列缺失指示（可以是含 `NaN` 的原生缺失列，也可以是 0/1 的旗帜列），一次拿到两类产物——① 行列带中文标签、带「总计」的 3×3 计数表；② 两个方向的条件概率（按 A 分组看 B 的缺失率、按 B 分组看 A 的缺失率）。它回答「谁嵌套谁 / 是否独立」，与 2.8（缺失列 × 异常列做卡方独立性检验）分工：2.8 测「缺不缺和异常不异常有没有关系」，本节能直接看嵌套方向。

**由哪几个函数拼成**：

| 环节 | 函数 / 写法 | 作用 |
| --- | --- | --- |
| 1 | `miss_indicator(s)` | 自动判断列型：全是 0/1 且无 `NaN` → 按 `eq(1)`（1=缺失）；其余 → 按 `isna()` |
| 2 | `Series.astype(int).to_numpy()` | 转成 0/1 数组按位置对齐，绕开原索引（重复索引会让 `crosstab` 报错，见 3.21） |
| 3 | `pd.crosstab()` + `reindex(index=[0,1], columns=[0,1], fill_value=0)` | 生成计数表并固定成 2×2，防止某类无样本时退化成 1×2 / 2×1 |
| 4 | `safe_div(分子, 分母)` | 分母为 0 时给 `NaN`，不除零报错 |
| 5 | 行 / 列合计做分母 | 算两向条件概率（分母分别是「行合计」与「列合计」） |
| 6 | `tab.loc['总计']` / `tab['总计']` | 在纯数值表上补合计行、合计列、右下角总人数，再换中文标签 |

```python
def nesting_check(col_a, col_b, data=None):
    """缺失嵌套检查：返回中文带合计的 2×2 表 + 两向条件概率。

    col_a, col_b : 参与检查的两个列名，col_a 作行、col_b 作列
    data         : 数据源，默认取 v_flag_unit（None 占位避免定义时绑定旧对象）
    """
    if data is None:
        data = v_flag_unit

    def miss_indicator(s):
        # 全是 0/1 且无 NaN 的列是旗帜列，1 才是缺失；其余列按 NaN 判断
        vals = set(s.dropna().unique())
        if vals and vals <= {0, 1} and not s.isna().any():
            return s.eq(1)
        return s.isna()

    def safe_div(num, den):
        # 某一行/列没有样本时给 NaN，不让它变成除零报错
        return num / den if den else float('nan')

    # 按位置对齐而不是按索引对齐，重复索引时 crosstab 才不会报错
    a = miss_indicator(data[col_a]).astype(int).to_numpy()
    b = miss_indicator(data[col_b]).astype(int).to_numpy()

    # 纯 0/1 表：行 1 = col_a 缺失、列 1 = col_b 缺失
    tab0 = pd.crosstab(a, b).reindex(index=[0, 1], columns=[0, 1], fill_value=0)

    # 方向一：按 A 分组，分母是行合计 → B 的缺失率
    p_b_given_a1 = safe_div(tab0.loc[1, 1], tab0.loc[1].sum())
    p_b_given_a0 = safe_div(tab0.loc[0, 1], tab0.loc[0].sum())
    # 方向二：按 B 分组，分母是列合计 → A 的缺失率
    p_a_given_b1 = safe_div(tab0.loc[1, 1], tab0[1].sum())
    p_a_given_b0 = safe_div(tab0.loc[1, 0], tab0[0].sum())

    # 展示表：先在纯数值表上补合计，再换成中文索引
    tab = tab0.copy()
    tab.loc['总计'] = tab0.sum()                     # 合计行：每列人数相加
    tab['总计'] = tab0.sum(axis=1)                   # 合计列：每行人数相加
    tab.loc['总计', '总计'] = tab0.to_numpy().sum()   # 右下角：总人数
    tab = tab.astype(int)                            # 加合计列带入的 NaN 收掉，回到整数
    tab.index = ['非缺失', '缺失', '总计']            # 行顺序是 0 / 1 / 合计，0 才是非缺失
    tab.columns = ['非缺失', '缺失', '总计']
    tab.index.name = col_a
    tab.columns.name = col_b

    cond = pd.DataFrame(
        {'条件概率': [p_b_given_a1, p_b_given_a0, p_a_given_b1, p_a_given_b0]},
        index=[
            f'P({col_b}缺 | {col_a}缺)',
            f'P({col_b}缺 | {col_a}不缺)',
            f'P({col_a}缺 | {col_b}缺)',
            f'P({col_a}缺 | {col_b}不缺)',
        ],
    )
    return tab, cond
```

**本机实测**（Python 3.14.4 / pandas 3.0.6 / numpy 2.5.4），以真实两列（`MonthlyIncome` × `Sentinel_value_flag`）为例，仅演示输出格式，判读逻辑见《Credits_EDA_EDA知识框架.md》1.6：

```text
Sentinel_value_flag     非缺失   缺失      总计
MonthlyIncome
非缺失                  120024  145  120169
缺失                    29141   80   29221
总计                   149165  225  149390

                                                条件概率
P(Sentinel_value_flag缺 | MonthlyIncome缺)   0.002738
P(Sentinel_value_flag缺 | MonthlyIncome不缺)  0.001207
P(MonthlyIncome缺 | Sentinel_value_flag缺)   0.355556
P(MonthlyIncome缺 | Sentinel_value_flag不缺)  0.195361
```

**怎么选型 / 边界**：

| 情况 | 处理 |
| --- | --- |
| 数据索引有重复 | 必须 `.to_numpy()` 按位置对齐；直接传 `Series` 会让 `crosstab` 报 `cannot reindex on an axis with duplicate labels`（见 3.21） |
| 某类缺失人数为 0 | `reindex(index=[0,1], columns=[0,1], fill_value=0)` 固定 2×2，否则会退化成 1×2 / 2×1 |
| 列其实是 0/1 异常标记 | `miss_indicator` 已按内容自动识别（1=缺失）；别把 `flag_DR` 这类 0/1 标记当缺失指示硬传进去 |
| 合计行列 | 只给人眼看；条件概率分母取 `tab0.loc[1].sum()` / `tab0[1].sum()`，**合计行列不进分母**，否则重复计数 |
| 中文标签顺序 | `reindex` 后行序是 `0`（非缺失）/ `1`（缺失），按位置贴标签时 0 在前要写「非缺失」，否则整张表方向反；想保险用 `rename({True:'缺失', False:'非缺失'})` 按值改 |

**一句话**：**先按位置对齐 → 固定 2×2 → 纯数值表算两向条件概率 → 再补中文合计行列；换分母就是换问题，嵌套看「A 不缺那组里 B 缺不缺」为不为 0。**

---

### 2.15 逻辑回归的完整实现：`add_constant` → `Logit.fit` → 系数 / OR → AUC

**解决什么问题**：给定一份 0/1 标签与若干特征，一次拿到六样东西——系数、标准误、z 值、p 值、OR 及区间、概率预测与 AUC。这是**推断型**建模；只要预测分数、不要解释时用 sklearn（2.9 是那个用法）。

**为什么主用 statsmodels**：LR 在信用场景不只用来打分，还要回答「哪个变量真的在起作用」「效应多大、方向对不对」。sklearn 的 `coef_` 只有点估计，**没有标准误、p 值、置信区间**；这些只能从 statsmodels 拿。

**由哪些函数拼成（六步）**

| 步 | 做什么 | 关键调用 |
| --- | --- | --- |
| ① | 定标签与特征 | `y = df[target]`、`X = df[cols]` |
| ② | 处理缺失与类别 | `dropna()`、`pd.get_dummies(drop_first=True)` |
| ③ | 加常数项 | `sm.add_constant(X)` |
| ④ | 拟合 | `sm.Logit(y, Xc).fit(disp=0)` |
| ⑤ | 读结果 | `summary()`、`params`、`conf_int()`、`np.exp()` |
| ⑥ | 评估 | `predict()` → `roc_auc_score` |

**完整代码（本项目实测跑通）**

```python
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

# ① 标签与特征：y 必须是 0/1
cols = ['RevolvingUtilizationOfUnsecuredLines', 'age',
        'DebtRatio', 'NumberOfOpenCreditLinesAndLoans']
d = df[['SeriousDlqin2yrs'] + cols].dropna()      # sm.Logit 不接受 NaN
y, X = d['SeriousDlqin2yrs'], d[cols]

# ② 类别变量先哑变量化；drop_first 避免与截距完全共线
# X = pd.get_dummies(X, columns=['region'], drop_first=True)

# ③ 加常数项：statsmodels 不会自动加
Xc = sm.add_constant(X)

# ④ 拟合：disp=False 关掉迭代日志
res = sm.Logit(y, Xc).fit(disp=0)

# ⑤ 系数、显著性、OR 拼成一张表
coef_table = pd.DataFrame({
    'coef': res.params,
    'se': res.bse,
    'z': res.tvalues,
    'p': res.pvalues,
    'OR': np.exp(res.params),
}).round(4)
print(coef_table)
print(np.exp(res.conf_int()).round(4))            # OR 的 95% 区间

# ⑥ 概率预测与 AUC
prob = res.predict(Xc)
print('AUC =', round(roc_auc_score(y, prob), 4))
```

**实测输出（statsmodels 0.15.0，n = 149390，坏样本率 0.067）**

| 参数 | coef | OR | z | p |
| --- | --- | --- | --- | --- |
| `const` | -0.9521 | 0.3859 | -25.253 | 0.000 |
| `RevolvingUtilizationOfUnsecuredLines` | -5.888e-05 | 0.9999 | -0.928 | 0.354 |
| `age` | -0.0330 | 0.9676 | -42.095 | 0.000 |
| `DebtRatio` | -1.609e-05 | 1.0000 | -1.617 | 0.106 |
| `NumberOfOpenCreditLinesAndLoans` | -0.0062 | 0.9938 | -2.838 | 0.005 |

`converged: True`；伪 R² 0.02853；AUC **0.6362**；预测概率范围 0.000212 ~ 0.161838。

**结果怎么读（四步顺序不能颠倒）**

| 步 | 看什么 | 判断 |
| --- | --- | --- |
| ① | `converged` | `False` 时后面所有数字都不可信，先调 `maxiter` 或查共线 |
| ② | `LLR p-value` | 检验「全体系数为 0」；`0.000` 说明模型整体比只有截距强 |
| ③ | 逐行 `p` 与 `z` | `p < 0.05` 且 `z` 绝对值大 → 该变量有独立贡献；`p` 大不等于没影响，可能是共线或被尺度淹没 |
| ④ | `coef` → OR | OR > 1 增加 y=1 的优势，OR < 1 降低；**必须连区间一起报** |

**跟 sklearn 的关系（「两边系数对不上」的根源）**

| | sklearn `LogisticRegression` | statsmodels `Logit` |
| --- | --- | --- |
| 默认正则 | **L2，`C=1.0`** | **无正则** |
| 系数与 sm 一致的条件 | `C=np.inf`（1.8 起 `penalty=None` 已废弃） | 默认即可 |
| 标准误 / p 值 | 无 | 有 |
| 主要输出 | `coef_` / `predict_proba` | `params` / `bse` / `pvalues` |
| 适用 | 只要分数、进 Pipeline | 要解释、要显著性 |

**实测等价性**：

```python
from sklearn.linear_model import LogisticRegression
sk = LogisticRegression(C=np.inf, max_iter=1000).fit(X, y)
np.abs(sk.coef_[0] - res.params[1:].values).max()    # 6.78e-07
roc_auc_score(y, sk.predict_proba(X)[:, 1])          # 0.6362  与 sm 相同
```

**默认 `C=1.0` 时两边系数不同，不是谁算错了**——sklearn 在偷偷做 L2 收缩，statsmodels 没有。这是最常被误判成 bug 的一处。

**边界条件与坑**

| 情况 | 实测表现 | 处理 |
| --- | --- | --- |
| 忘加常数项 | **不报错**，系数全变（`age` 从 -0.0330 变 -0.0504），AUC 几乎不动（0.6362 → 0.6363） | 永远先 `add_constant`；AUC 看不出这个错 |
| 完全分离 | 0.15 版不抛异常，发 `PerfectSeparationWarning` + `ConvergenceWarning`，系数 47、SE 999 | 删掉泄漏列；或 `fit_regularized(alpha=...)` |
| exog 含 NaN | `MissingDataError: exog contains inf or nans` | `dropna()` 或先填补 |
| 类别列未编码 | 转 numpy 时报 `ValueError: Pandas data cast to numpy dtype of object` | `get_dummies(drop_first=True)` |
| 强共线 | 系数符号反常、SE 巨大、`p` 值集体变大 | 看相关矩阵 / VIF，删一列 |
| 样本不平衡 | 系数仍可估，概率整体偏低 | 别用准确率评估，用 AUC / KS |
| 想要「概率变化」 | 系数本身不是概率变化 | `res.get_margeff()`（1.6） |
| 想加正则 | `Logit.fit` 没有正则参数 | `fit_regularized(alpha=0.01, L1_wt=0)` |

**实测：完全分离长什么样**

```python
Xbad = Xc.copy()
Xbad['leak'] = (y == 1).astype(int)          # 故意泄漏标签
res_bad = sm.Logit(y, Xbad).fit(disp=0)

res_bad.params['leak']      # 47.0
res_bad.bse['leak']         # 999.24
```

sklearn 在同样数据上给 **38.09**，同样不报错。**「系数异常大 + 标准误爆炸」就是分离信号**，不是模型学得好。

**一句话**：**`add_constant` 不能省，`converged` 先看，`p` 值与 OR 一起报，AUC 单独看；跟 sklearn 系数对不上，先查对面是不是默认开了 L2。**

### 2.16 按条件批量改值：`loc` 赋值 + `where` / `mask` / `np.where` / `clip` 选型

**要解决什么问题**

`replace` 认「值」不认「条件」：`replace({96: np.nan})` 只能改确定的取值，改不了「所有大于阈值的」。按条件改值有四种写法，差别落在三个维度上：

| 维度 | 为什么要先想清楚 |
| --- | --- |
| 改不改原表 | EDA 阶段通常要留原值做对照，覆盖了就回不去 |
| NaN 怎么处理 | `NaN > 阈值` 恒为 False，不同写法对 NaN 的处置正好相反 |
| 一次能改多少 | 单列 / 多列 / 整行、同一个值 / 每行不同的值，写法互不通用 |

**由哪几个函数拼成**

核心是 `loc` 的三段式 `df.loc[行条件, 列] = 值`：行条件放布尔 Series，列放列名或列名列表，右边放标量或与命中行等长的序列。

```python
import numpy as np
import pandas as pd

df = pd.DataFrame({'amount': [100, 200, 300, 400.0],
                   'score': [10, 20, 30, 40],
                   'flag': [0, 0, 1, 1]})

# ① 单列 + 标量：最常用，命中行的整列换成一个值
df.loc[df['amount'] > 250, 'flag'] = 0

# ② 多列 + 标量：标量广播到所有命中行、所有指定列
df.loc[df['amount'] > 250, ['flag', 'score']] = 0

# ③ 多列 + 二维列表：按行配对，每行给不同的值
df.loc[df['amount'] > 250, ['score', 'flag']] = [[99, 1], [88, 1]]

# ④ 整行：冒号代表所有列，注意会把整行拉成同一个 dtype
df.loc[df['amount'] > 250, :] = 0
```

不想覆盖原表时，走造新列的一路：

```python
# 二选一：条件为真取 250，否则取原值
df['amount_cap'] = np.where(df['amount'] > 250, 250, df['amount'])

# 三档以上：条件列表 + 取值列表 + default
df['band'] = np.select([df['amount'] <= 100, df['amount'] <= 300],
                       ['low', 'mid'], default='high')

# 单列条件替换：条件为真换、条件为假换、越界截断
s = pd.Series([100.0, np.nan, 400.0])
s.mask(s > 250, 250)      # [100.0, nan, 250.0]
s.where(s <= 250, 250)    # [100.0, 250.0, 250.0]，NaN 被换掉
s.clip(upper=250)         # [100.0, nan, 250.0]
```

**怎么选型**

| 写法 | 改原表 | NaN 命运 | 改多列 | 场景 |
| --- | --- | --- | --- | --- |
| `df.loc[cond, 'col'] = v` | 是 | 不动 | 否 | 单列按条件改 |
| `df.loc[cond, ['a', 'b']] = 0` | 是 | 不动 | 是，同值 | 多列一起置同一个值 |
| `df.loc[cond, ['a', 'b']] = [[...]]` | 是 | 不动 | 是，逐行不同 | 分段打标、批量纠正 |
| `df.loc[cond, :] = 0` | 是 | 不动 | 整行 | 明显错误行整行重置 |
| `np.where(cond, v, s)` | 否 | 保留（走 else） | 逐列 | 生成新列，不动原列 |
| `np.select([c1, c2], [v1, v2], default)` | 否 | 保留 | 逐列 | 三档以上分箱打标 |
| `s.mask(cond, v)` | 否 | 保留 | 否 | 条件为真时替换 |
| `s.where(~cond, v)` | 否 | 被替换 | 否 | 条件为假时替换，NaN 会中招 |
| `s.clip(lower, upper)` | 否 | 保留 | 逐列 | 缩尾截断 |

**边界条件**

1. **链式赋值在 pandas 3.0 完全不生效**：`df[cond]['col'] = v` 抛 `ChainedAssignmentError`，原值一个都不变。`df[cond]` 拿到的是副本，改副本不回写；必须一次索引写完 `df.loc[cond, 'col'] = v`。
2. **int 列不能直接赋浮点**：`df.loc[cond, 'n'] = 2.5` 在 int64 列上报 `TypeError: Invalid value '2.5' for dtype 'int64'`；先 `df['n'] = df['n'].astype('float')` 再赋。旧教程里「赋值会自动升 float」的说法在 pandas 3.0 已不成立。
3. **右边给 Series 按索引对齐，给 ndarray 才按位置**：索引对不上直接变 NaN，dtype 被迫升为 float。
4. **多列赋一维 list 是「一行模板」**：一维 `[7, 7.5]` 会让所有命中行都变成这一行的值；要每行不同必须给二维 `[[7, 7.5], [8, 8.5]]`；长度既不等列数也不等行数的序列报 `ValueError: Must have equal len keys and value when setting with an iterable`。
5. **`mask` 与 `where` 对 NaN 相反**：`NaN > 250` 为 False，所以 `mask` 不碰 NaN，`where` 会把 NaN 当成「条件不满足」替换掉。
6. **条件里的 NaN 恒不被选中**：`s > 2` 对 NaN 返回 False；想连缺失一起处理要显式写 `s.isna() | (s > 2)`。
7. **`loc` 直接改原表**：要留原值先复制一列，或在 `copy()` 出来的视图上改。
8. **多条件每个都要括号**：`df.loc[(df['a'] > 1) & (df['b'] < 2), 'c'] = 0`；用 `and` / `or` 报 `ValueError: The truth value of a Series is ambiguous`。

**本机实测**（Python 3.14.4 / pandas 3.0.6 / numpy 2.5.4）

- 链式赋值：`ChainedAssignmentError`，赋值后原列仍是 `[0, 2, 0, 1]`。
- int 列赋 `2.5`：`TypeError: Invalid value '2.5' for dtype 'int64'`；先 `astype('float')` 后成功，dtype 变 `float64`。
- Series 赋值：传 `pd.Series([99, 88], index=['r2', 'r1'])`，结果 `r1=88`、`r2=99`，与传入顺序无关；索引写成 `[10, 11]` 时两行都变 NaN、dtype 升 `float64`。
- 多列赋值：二维 `[[7, 7.5], [8, 8.5]]` 逐行变 `[7, 7.5]` 与 `[8, 8.5]`；一维 `[7, 7.5]` 则两行都是 `[7, 7.5]`。
- `mask(s > 250, 250)` → `[100.0, nan, 250.0]`；`where(s <= 250, 250)` → `[100.0, 250.0, 250.0]`；`clip(upper=250)` → `[100.0, nan, 250.0]`。

**记忆点**：要动原表就 `loc[条件, 列] = 值`，一句话写完；要留原表就 `np.where` / `np.select` / `mask` / `clip` 造新列。凡是看到 `df[...][...] = ` 这种两段式中括号，一律改成 `loc`。

---

### 2.17 单变量 AUC 的两种算法：`roc_auc_score` 扫阈值 vs `mannwhitneyu` 数配对

**解决什么问题**：同一列分数算 AUC 有两条完全不同的路——一条几何（扫遍阈值、积分折线），一条代数（数配对、除以配对数）。两条路必然给出同一个数，**所以「两个数对不对得上」就是最好的自检**：差在 1e-10 以上，说明样本口径或方向出了问题，而不是「两种算法本来就该不同」。

**由哪些函数拼成**

| 路线 | 函数 | 内部做什么 | 产出 |
| --- | --- | --- | --- |
| A 几何 | `roc_auc_score(y, x)` | 排序 → 每个不同取值当阈值 → 每档 `(FPR, TPR)` → 梯形 | 直接给 AUC |
| B 代数 | `mannwhitneyu(bad, good, alternative='greater')` | 混合排序 → 数「坏赢好」的配对 → 给 \(U\) | 要自己除 `n₁n₀` |

原理（为什么两条路通到同一个数）见《Credits_EDA_EDA统计原理.md》2.12 第六、八节与 2.18 第六节；这里只写怎么跑。

**关键代码（本项目 10 个变量一次跑完并互相对账）**

```python
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import mannwhitneyu

df    = pd.read_csv('data/GiveMeSomeCredit/cs-training.csv')
y_col = 'SeriousDlqin2yrs'

cols = [
    'RevolvingUtilizationOfUnsecuredLines', 'age',
    'NumberOfTime30-59DaysPastDueNotWorse', 'DebtRatio', 'MonthlyIncome',
    'NumberOfOpenCreditLinesAndLoans', 'NumberOfTimes90DaysLate',
    'NumberRealEstateLoansOrLines', 'NumberOfTime60-89DaysPastDueNotWorse',
    'NumberOfDependents',
]

rows = []
for col in cols:
    sub = df[[col, y_col]].dropna()        # x/y 必须同一批行，两条路才可比
    y   = sub[y_col].astype(int).to_numpy()
    x   = sub[col].to_numpy()
    bad, good = x[y == 1], x[y == 0]

    auc_sk = roc_auc_score(y, x)                                  # A 路
    auc_mw = mannwhitneyu(bad, good, alternative='greater').statistic / (len(bad) * len(good))  # B 路

    rows.append({'变量': col, 'n': len(sub),
                 'AUC_sklearn': round(auc_sk, 6), 'AUC_MWU': round(auc_mw, 6),
                 '差值': f'{abs(auc_sk - auc_mw):.1e}'})

print(pd.DataFrame(rows).to_string(index=False))
```

正常输出里 `差值` 一列全是 `0.0e+00` 或 `1.1e-16`。**一旦出现 `1e-03` 这种量级，先查 `dropna` 是否两边一致，再查 `bad`/`good` 有没有放反。**

**怎么选型**

| 场景 | A（sklearn） | B（MWU） |
| --- | --- | --- |
| 只要一个 AUC 数值 | ✅ 一行 | 需两行 |
| 同时要画 ROC 曲线 | ✅ `roc_curve` 顺手出 | ❌ 只给一个数 |
| 同时要 p 值（缺失 vs 完整、两期是否不同） | ❌ 不算 p | ✅ 顺手拿到 |
| 上百个变量批量跑 | 慢一点（要生成折线点） | ✅ 只排一次序 |
| 要 95% 置信区间 | 仍需 bootstrap | 仍需 bootstrap（`U` 只给点估计） |

**边界条件（四条，都会让两条路对不上）**

1. **缺失口径必须一致**：两条路都要用**同一批 `dropna()` 后的行**。`roc_auc_score` 吃全表、MWU 吃子集，`n₁n₀` 就变了，差出来的不是算法差异。
2. **方向必须固定**：`bad` 永远是 MWU 的第一个参数。顺序反了，MWU 给 `1 − AUC`，而 sklearn 不会自动翻，两边立刻打架。
3. **`alternative` 只改 p 值，不改 `statistic`**：本机 scipy 1.18.1 实测，`a=[3,5]`、`b=[1,2,4]` 在 `'less'` / `'greater'` / `'two-sided'` 三档下 `statistic` 都是 `5.0`（都是第一组的 \(U\)），差异只在 `pvalue`（`0.9` / `0.2` / `0.4`）。所以算 AUC 用哪个都不改数值；仍建议写 `'greater'`，让 p 值的检验方向与 AUC 的语义一致（「坏组更大」）。旧版本 scipy 的双尾定义曾经不同，跨版本复现时要重新验证这一条。
4. **空组直接报错**：`bad` 或 `good` 长度为 0 时两条路都会抛异常；抽样后先断言 `len(bad) > 0 and len(good) > 0`。

**本机实测的一致性**（Python 3.14.4 / sklearn 1.9.1 / scipy 1.18.1 / numpy 2.5.4，400 行模拟数据、193 坏 + 207 好）

| 数据形态 | `roc_auc_score` | `U/(n₁n₀)` | 差值 |
| --- | --- | --- | --- |
| 连续、几乎无并列 | 0.7029611274 | 0.7029611274 | `1.11e-16` |
| 离散、大量并列（0/1/2 三档） | 0.8860103627 | 0.8860103627 | `0.0` |

第二行是**并列值**的验证：两条路都按「平局算 0.5」处理，所以差值为 0。谁要是先把并列拆开（`rank(method='first')` 或加抖动），差值立刻变成正数，AUC 也随之虚增。

**产出字段（直接进 2-1 总表）**：`auc`、`n_auc`（该变量参与计算的样本量）、`mono`（单调性）、`auc_lo` / `auc_hi`（百分位 bootstrap 区间，写法见《Credits_EDA_EDA统计原理.md》2.5 的 C 支）。`n_auc` 必须与 AUC 同表出现，否则跨变量比较时看不出样本差异。

**记忆点**：**A 路把 ROC 折线积分，B 路把配对胜场数除以配对数；两条路是同一个数，跑出来对不上先查口径和方向，不要怀疑算法。**

---

### 2.18 有放回 / 无放回的随机抽样：`replace` 管什么、该用哪个函数

**解决什么问题**：同一句「抽 n 个」，放回与不放回是两套完全不同的概率机制——放回时每次面对的都是完整池子，抽取之间互不影响；不放回时池子逐个变小，抽走一个就少一个。代码上只差一个 `replace`，但它决定了造出来的下标是「可重复的 n 个」还是「互不相同的 m 个」，进而决定统计量该配哪个方差口径。写错不会报错，只会让结果悄悄偏掉。

**由哪些函数拼成**

| 需求 | 写法 | 抽签对象 | 会不会重复 |
| --- | --- | --- | --- |
| 无放回抽 m 个下标 | `rng.choice(n, size=m, replace=False)` | 任意数组或整数池 | 不会 |
| 无放回，等价写法 | `rng.permutation(n)[:m]` | 只能洗整数区间或数组 | 不会 |
| 有放回抽 n 个下标 | `rng.integers(0, n, n)` | 连续整数区间 | 会 |
| 有放回，等价写法 | `rng.choice(n, size=n)`，默认 `replace=True` | 任意数组 | 会 |
| pandas 有放回抽行 | `df.sample(n=k, replace=True)` | 行索引 | 会 |
| pandas 无放回抽行 | `df.sample(n=k, replace=False)` | 行索引 | 不会 |

**关键代码**

```python
import numpy as np

rng = np.random.default_rng(42)
n, m = len(X), 200

idx = rng.choice(n, size=m, replace=False)   # 无放回：m 个行号互不相同
idx = rng.integers(0, n, n)                  # 有放回：n 个行号可重复

X[idx], y[idx]                               # 特征与标签必须用同一个 idx 切，配对才不被打散
```

**`replace` 到底控制什么**

| 层面 | `replace=True` | `replace=False` |
| --- | --- | --- |
| 池子 | 抽完放回，始终 n 个 | 抽完不放回，逐个变少 |
| 抽取之间 | 独立同分布 | 负相关（抽走一个，剩下的概率上升） |
| 同一位置被抽中次数 | 0、1、2 … n 次 | 只能 0 或 1 次 |
| 计数分布 | 多项分布 | 多元超几何分布 |
| 计数方差 | `m·p(1−p)` | `m·p(1−p)·(N−m)/(N−1)` |
| 抽 n 个的结果 | 有重复有缺席，唯一值约 `0.632n` | 恰好是原样本的一次排列 |

分布与方差的推导见《Credits_EDA_EDA统计原理.md》2.5 第一节（模具表）、2.6（置换）与 2.22（bootstrap）。

**一个必须分开的细节：`replace` 管位置，不管值**

```python
vals = np.array(['a', 'a', 'b'])     # 两个 'a' 在两个不同位置上
rng.choice(vals, 2, replace=False)   # 可能是 ['a', 'a']
```

结果里出现相同值，过程**仍然是无放回**——抽走的是两个不同位置。反过来，元素值各不相同时（比如行号 `0..n-1`）两者看不出区别，这正是把 `replace` 误读成「结果去不去重」的根源。要去重是 `np.unique` / `drop_duplicates` 的事，不是这个参数的事。

**怎么选型**

| 要做什么 | 需要什么分布 | 该写 |
| --- | --- | --- |
| 置换检验：打乱标签与样本的对应 | m 个位置是 n 个里等概率的 m 元子集（无放回） | `choice(n, m, replace=False)` 或 `permutation(n)[:m]` |
| bootstrap：模拟从经验分布独立重抽 | n 次独立同分布（有放回） | `integers(0, n, n)` |
| K 折交叉验证分折 | 每个样本只进一折（无放回） | `permutation(n)` 后切段 |
| 从表里抽一批行做快速试验 | 一行只要一次（无放回） | `df.sample(k, replace=False)` |

判断口径不是「哪个函数更快」，而是「H₀ 要求的下标集合允不允许重复」。先按分布形态定放不放回，再在等价的写法里按性能和可读性挑一个。

**边界条件**

1. **无放回抽超量直接报错**：`choice(10, 20, replace=False)` → `ValueError: Cannot take a larger sample than population when replace is False`。池子不够是数学上不可能，不是 numpy 挑剔。
2. **`integers` 没有 `replace` 形参**：`rng.integers(0, 10, 5, replace=False)` → `TypeError: integers() got an unexpected keyword argument 'replace'`。它天生有放回，要做无放回只能换函数。
3. **`choice` 默认 `replace=True`**：漏写 `replace=False` 不报错，直接变成有放回，这是置换里最常见的静默错误。
4. **无放回可以配权重**：`choice(10, 3, replace=False, p=np.full(10, 0.1))` 合法，实现上是「抽一个就把它的权重去掉再归一化」，不是一次性算好。
5. **`size` 省略时返回标量**：`choice` 与 `integers` 都一样；后面要拿去索引就得显式写 `size=1`。
6. **`df.sample` 的报错文本加了引号**：`Cannot take a larger sample than population when 'replace=False'`，语义与 numpy 一致，字符串不同。

**本机实测**（Python 3.14.4 / numpy 2.5.4 / pandas 3.0.6）

| 调用 | 结果 |
| --- | --- |
| `rng.choice(10, 10, replace=False)` | `[8 1 2 0 9 5 4 6 7 3]`，排序后恰为 `0..9` |
| `rng.choice(1000, 200, replace=False)` × 1000 次 | 唯一值数始终 200，出现重复的次数为 0 |
| `rng.choice(100, 20)` 与 `rng.integers(0, 100, 20)` 同种子 | 逐位相同（`[94 62 68 89 57 77 83 22 5 30 …]`） |
| `np.unique(rng.integers(0, 100000, 100000))` | `63269`，占 `0.6327`，约 36.7% 的下标一次都没被抽到 |
| `rng.permutation(10)[:5]` | `[0 8 4 9 2]`，5 个互不相同 |
| `rng.choice(np.array(['a','a','b']), 2, replace=False)` × 200 次 | 出现 `('a','a')` 72 次；结果只可能是 `(a,a)` / `(a,b)` / `(b,a)` |
| `df.sample(n=20, replace=True)` | 20 行里只有 19 个不同索引，某一行被抽中两次 |
| `df.sample(n=20, replace=False)` | 20 个索引互不相同 |

第二行的 `0.6327` 与理论值 \(1-e^{-1}=0.6321\) 相符；有放回抽 n 个，永远抽不齐全部，这就是它与无放回最直观的差别。第四行里同种子逐位相同，说明 `a` 给整数且 `p=None` 时，`choice(replace=True)` 与 `integers` 给的是同一批下标，不是「统计上等价、数值上不同」。

**别把这两个同名词混在一起**

| 写法 | 身份 | 管什么 |
| --- | --- | --- |
| `rng.choice(a, n, replace=False)` | **参数** | 抽完放不放回 |
| `df.sample(n, replace=True)` | **参数** | 抽完放不放回（与 numpy 同义） |
| `df.replace(96, np.nan)` | **方法** | 把等于某值的格子换成另一个值 |
| `df.replace(..., inplace=True)` | 方法 + **参数** | `inplace` 才管「是否在原对象上改」 |

「原地修改」那个开关叫 `inplace`；`replace` 只是恰好也有一个「替换值」的**方法**同名。两者的区别是「放不放回」与「在不在原地改」，没有半点关系。

**记忆点**：**`replace=True` 抽完放回 → 抽取独立 → 计数走多项分布、方差约 `E`；`replace=False` 抽完不放回 → 抽取负相关 → 计数走超几何分布、方差 `E(1−p)`。它管的是位置放不放回，不是结果去不去重；「原地改」叫 `inplace`。**

---

### 2.19 两张表是否描述同一件事：`assert` + `set`

**解决什么问题**：同一个口径被两张表描述——一张给人读（分箱口径表 `BIN_SPEC`，写明切法与理由），一张给机器跑（可执行切法字典 `CUT_PLAN`，键是变量名、值是分箱参数）。改口径时只改了其中一张，另一张没跟上。这种不同步**不会报错**：循环少跑一个变量、拼表错位一行，或者某个变量悄悄从结果里消失，最后算出来的 IV 与 AUC 都是错的，而中间没有任何异常提示。要在算数之前插一道「不一致就立刻停下」的检查。

**由哪些函数拼成**：`set(dict)` 取键 → `set(Series)` 取值 → `==` 比集合 → `assert` 断言失败即抛错。

**关键代码**

```python
# 一张表给人读，一张表给机器跑；改切法两处都要改
CUT_PLAN = {
    'RevolvingUtilizationOfUnsecuredLines': ('zero_qcut', 10),
    'DebtRatio': ('zero_qcut', 10),
    'age': ('edges', [0, 30, 40, 50, 60, 70, np.inf]),
    # … 共 10 个键
}

assert set(CUT_PLAN) == set(BIN_SPEC['变量']), '与 BIN_SPEC 不同步'
```

同一份代码里更省事的一种写法：用对称差直接说出差在哪几个。

```python
_diff = set(AUC_COLS) ^ set(BIN_SPEC['变量'])
assert not _diff, f'与 AUC_COLS 不一致: {_diff}'
```

**`set()` 对不同对象取什么**（这一步搞错，后面比的就不是同一个维度）

| 传入 | `set()` 取什么 | 本项目对应 |
| --- | --- | --- |
| 列表 / 元组 | 里面的元素 | `set(['a','b'])` → `{'b','a'}` |
| **字典** | **键**，不取值 | `set(CUT_PLAN)` 拿到 10 个变量名 |
| **Series** | **值**，不取索引 | `set(BIN_SPEC['变量'])` 拿到 10 个变量名 |
| 字符串 | 拆成单个字符 | `set('abc')` → `{'b','a','c'}` |

第三行是 pandas 场景最常用的：`set(df['列'])` 拿的是这一列出现过的**去重值**，不是行索引。要拿索引得写 `set(df.index)`。

**为什么不能直接用 `==`**

`set` 在这里不是可选的，是必须的——直接比较会拿到完全不同的东西：

| 写法 | 返回 | 问题 |
| --- | --- | --- |
| `CUT_PLAN == BIN_SPEC['变量']` | 一串布尔值 | 字典与 Series 按位置逐元素比，不是「相等 / 不等」 |
| `list(CUT_PLAN) == list(BIN_SPEC['变量'])` | 一个布尔值 | **顺序必须完全一致**才为 `True`，换个行序就误报 |
| `set(CUT_PLAN) == set(BIN_SPEC['变量'])` | 一个布尔值 | 只比「有哪些」，顺序与重复都不管 |

第三种才对得上意图：**不关心 `BIN_SPEC` 里谁排第一行，只关心这 10 个变量是不是同一批。**

**`assert` 的写法与三个坑**

| 写法 | 结果 |
| --- | --- |
| `assert 条件, '消息'` | 条件为真时什么都不做；为假时抛 `AssertionError: 消息` |
| `assert(条件, '消息')` | **括号把两个东西包成了元组**，元组非空恒为真，断言永远不生效 |
| 条件后面的字符串 | 是失败时抛出的错误文本，不是注释 |

第二个写法在 Python 3.14 下会额外给一条 `SyntaxWarning: assertion is always true, perhaps remove parentheses?`，但它**仍然照常跑完**。看到这条警告就去掉括号。

第三个坑更要紧：`python -O`（优化模式）运行时，解释器会把所有 `assert` 语句**整条删除**。所以 `assert` 只能当开发期自检，不能当业务校验——校验用户输入、校验外部文件格式这类必须生效的检查，要用 `if not 条件: raise ValueError('消息')`。

**能抓住什么、抓不住什么**

| 情形 | 能否发现 |
| --- | --- |
| `CUT_PLAN` 漏了一个变量 | 能 |
| `CUT_PLAN` 多了一个 `BIN_SPEC` 里没有的 | 能 |
| 两边变量名拼写不一致 | 能 |
| 两边顺序不同 | 不报，也不该报 |
| `BIN_SPEC` 里同一变量重复出现两行 | **抓不到**，`set` 会把重复吸收 |

最后一行是这个写法的边界：它查的是「名单是否一致」，不是「表里有没有重复行」。要查重复另写一句：

```python
assert not BIN_SPEC['变量'].duplicated().any(), '变量列有重复'
```

**`==` 与 `^` 的差别在失败信息**

| 写法 | 失败时看到 |
| --- | --- |
| `set(A) == set(B)` | `AssertionError: 与 BIN_SPEC 不同步`——只说不一致，不说是谁 |
| `set(A) ^ set(B)` 存进 `_diff` 再断言 | `AssertionError: 与 AUC_COLS 不一致: {'NumberOfDependents'}`——直接点名 |

`^` 是对称差（只在一边出现的元素）。差集 `-` 是单向的：`set(A) - set(B)` 只给「A 有、B 没有」，查「B 有、A 没有」还要再算一次，所以对「两边是否一致」这个用途，`^` 一步到位。

**本机实测**（Python 3.14.4 / pandas 3.0.6）

| 调用 | 结果 |
| --- | --- |
| `set({'a':1,'b':2})` | `{'b', 'a'}`，取键 |
| `set(pd.Series(['a','b','a']))` | `{'b', 'a'}`，取值并去重 |
| `set('abc')` | `{'b', 'a', 'c'}`，字符串被拆成单个字符 |
| `set({'a':1,'b':2}) == {'b','a'}` | `True`，顺序不影响 |
| `set(pd.Series(['a','a'])) == {'a'}` | `True`，重复抓不到 |
| `set({'a':1,'b':2}) ^ {'a','c'}` | `{'b', 'c'}` |
| `set({'a':1,'b':2}) - {'a'}` | `{'b'}`，只有左边独有项 |
| `assert(False, 'never')` | 不抛错，继续执行，同时给 `SyntaxWarning: assertion is always true` |
| `assert set({'a':1}) == {'a','c'}, 'msg-mismatch'` | `AssertionError: msg-mismatch` |
| `python -O` 下执行 `assert False, 'boom'` | 整条跳过，后续语句照常执行 |

**记忆点**：**`set(dict)` 取键、`set(Series)` 取值，两边取的是同一个维度才比得起来；要比「有哪些」不能用 `==` 直比有序容器，必须先进 `set`。`assert` 只在开发期有效，写法别加括号，更不能拿它校验外部输入——`python -O` 会把它整条删掉。**

---

### 2.20 数曲线的拐点：`np.diff` + `np.sign` 两次差分法

**解决什么问题**：分箱之后要判断 WOE 随箱号的走势——理想是单调（一路升或一路降），拐点越多说明这段关系越不稳。10 个变量 × 10 个箱靠肉眼看 100 个数字不现实，得让代码自己数「掉头了几次」。难点在于：直接把相邻差值的非零个数当拐点数会错两次，一次错在「涨得慢」，一次错在「停了一下」。

**由哪些函数拼成**：`np.diff` 求变化量 → `np.sign` 压成三态方向 → 布尔索引去 0 → 再 `np.diff` 一次数变向。

**关键代码**

```python
def count_turns(w):
    """数 WOE 序列的拐点个数；缺失箱不参与。"""
    s = np.sign(np.diff(w))        # ① 相邻差 → 三态方向
    s = s[s != 0]                  # ② 删掉平台期
    return 0 if len(s) < 2 else int((np.diff(s) != 0).sum())   # ③ 再差一次数掉头
```

调用侧（`bin_table` 循环里）：

```python
w = g['woe'].to_numpy()
if _c in ('MonthlyIncome', 'NumberOfDependents'):
    w = w[:-1]                                   # 缺失箱编号最大排在末尾，切掉末项
t = count_turns(w)
mono = ('单调↑' if w[-1] > w[0] else '单调↓') if t == 0 else f'非单调（{t} 个拐点）'
```

**四步各自在干什么**

| 步 | 代码 | 输入 → 输出 | 作用 |
| --- | --- | --- | --- |
| ① | `np.diff(w)` | n 个值 → n−1 个差 | 每步走了多远（带正负） |
| ② | `np.sign(...)` | 差 → `{+1, 0, -1}` | 丢掉幅度，只留方向 |
| ③ | `s[s != 0]` | 去掉 0 | 平台期不算掉头 |
| ④ | `(np.diff(s) != 0).sum()` | 符号序列 → 拐点数 | 相邻方向不同即拐点 |

**为什么必须两次 `diff`**

两次各挡一种误判：

| 写法 | 输入 `[1, 3, 4]` | 输入 `[1, 2, 2, 3]` |
| --- | --- | --- |
| 只数 `np.diff(w) != 0` | `[2, 1]` → 误报 2 个 | `[1, 0, 1]` → 误报 2 个 |
| 少了 `sign`，直接 `diff` 两次 | 再差得 `[-1]` → 误报 1 个 | 同样误判 |
| 完整四步 | `sign=[1,1]`，再差 `[0]` → **0** | 去 0 得 `[1,1]`，再差 `[0]` → **0** |

第一行错在把「涨 2」和「涨 1」当成两次事件——幅度不同不等于方向不同，`sign` 就是修这个的。

第二行错在把「停一下」当成掉头——`[1,2,2,3]` 里那两个 `1` 中间夹着一个 `0`，不删掉就会被拆成「升、平、升」三段，再差一次冒出两个非零。`s[s != 0]` 就是修这个的。

**七例手推**

| `w` | `diff` | `sign` | 去 0 后 | 再 `diff` | 拐点 |
| --- | --- | --- | --- | --- | --- |
| `[1,2,3,4]` | `[1,1,1]` | `[1,1,1]` | `[1,1,1]` | `[0,0]` | 0 |
| `[4,3,2,1]` | `[-1,-1,-1]` | `[-1,-1,-1]` | 同左 | `[0,0]` | 0 |
| `[1,2,1]` | `[1,-1]` | `[1,-1]` | 同左 | `[-2]` | 1 |
| `[1,2,3,2]` | `[1,1,-1]` | `[1,1,-1]` | 同左 | `[0,-2]` | 1 |
| `[1,2,1,2]` | `[1,-1,1]` | `[1,-1,1]` | 同左 | `[-2,2]` | 2 |
| `[1,2,2,3]` | `[1,0,1]` | `[1,0,1]` | `[1,1]` | `[0]` | 0 |
| `[1,1,1]` | `[0,0]` | `[0,0]` | `[]` | — | 0 |

第七例走的是 `len(s) < 2` 分支：符号段不足 2，没有相邻方向可比，直接返回 0，不再进第二次 `diff`。

**`len(s) < 2` 这一支挡的是什么**

数拐点的前提是「至少两段方向」。只有一段时（一路升或一路降）不存在掉头，零段时（全程持平）更不存在。这一支顺带挡住了 `n = 1` 的输入：`np.diff` 得空数组，`s` 也为空，不会在第二次 `diff` 上空转。

**边界与坑**

| 情形 | 行为 |
| --- | --- |
| `w` 里夹 `NaN` | `np.sign(nan)` 仍是 `nan`，而 `nan != 0` 为真，② 过滤不掉；`diff` 遇 `NaN` 得 `NaN`，`NaN != 0` 也为真，会**虚增**拐点 |
| 全程持平 | `s` 为空 → 返回 0；但调用侧 `w[-1] > w[0]` 为假，标签会打成「单调↓」，与事实不符（概率极低） |
| 只有 1 个箱 | `w[0]` 与 `w[-1]` 是同一个数，方向标签无意义 |
| 浮点极小差异 | 不影响，只比符号不比大小 |
| 返回值类型 | `int(...)` 转原生整数，避免 `np.int64` 混进字符串拼接与报表 |

第一行是关键：docstring 写「缺失箱不参与」，但函数体里没有一行处理 `NaN`，真正剔除靠的是调用侧那句 `w = w[:-1]`——`assign_bins` 把缺失箱编成最大箱号，所以它总排末尾。把这一句挪走或删掉，这颗雷就响了。

**与 2.5 的分工**

两节都靠 `np.diff`，但数的东西不同：

| | 2.5 游程计数 | 2.20 拐点计数 |
| --- | --- | --- |
| 输入 | 0/1 掩码 | 任意有序数值 |
| 差分前 | 已经是两态 | 连续值，需先 `sign` |
| 数什么 | 状态切换次数 | 方向的切换次数 |
| 公式 | `1 + count_nonzero(diff)` | `count_nonzero(diff(sign))` |
| 平台期 | 不存在 | 必须显式删除 |

一句话记：2.5 数「断点」，2.20 数「掉头」。

**为什么不写成循环**

状态机写法要遍历、记上一个方向、比对、计数，四个变量加一个 `for`；这里换成两个向量化算子，逻辑全压在「符号序列的差分」上，没有中间状态要维护。这是差分法的典型收益：**把「相邻比较」变成「一次整体运算」**。

**记忆点**：**`np.sign(np.diff(w))` 那层 `sign` 不能省——省了就分不清「涨得慢」和「掉头」；`s[s != 0]` 也不能省——省了就分不清「停一下」和「掉头」。两次 `diff` 各管一件事：第一次求变化量，第二次求方向变化。**

---

## 三、易错要点提示

### 3.1 `replace()` 的六个坑：整值匹配、`inplace`、dtype

| 坑 | 现象 | 正确做法 |
| --- | --- | --- |
| 拿它当子串替换 | `['196', '96'].replace(96, 0)` 毫无变化 | 字符串用 `.str.replace` |
| 以为支持通配 | 想替换 `"0.*"` 这类模式却不动 | 加 `regex=True` |
| `inplace=True` 又赋值 | `s = s.replace(..., inplace=True)` 得到 `None` | 二选一 |
| 对整表直接 replace | 全表所有列的 96/98 都被换掉 | 先 `df[cols]` 选好列 |
| 以为 dtype 不变 | `int64` 变成 `float64` | 正常，`NaN` 只能存在浮点里 |

### 3.2 `replace()` 写成全角逗号 → SyntaxError

```python
train_set[cols] = train_set[cols].replace([96，98], np.nan)
#                                          ↑ 全角逗号，SyntaxError: invalid character '，'
```

- 中文输入法下打逗号最容易带出 `，`（U+FF0C）。Python 只认 `,`（U+002C）。
- 报错信息通常指向 "invalid character"，看到中文标点就先查这一处。
- 同类问题：全角括号 `（）`、全角引号 `“”`、全角冒号 `：`。

### 3.3 `rng.choice()` 的七个坑：`replace` 默认是 `True`

| 坑 | 报错 / 现象 | 正确做法 |
| --- | --- | --- |
| `replace=False` 且 `size > len(a)` | `ValueError: Cannot take a larger sample than population when replace is False` | `size` 不能超过候选数 |
| `p` 与 `a` 不等长 | `ValueError: a and p must have same size` | 两者一一对应 |
| `p` 和不等于 1 | `ValueError: Probabilities do not sum to 1. See Notes section of docstring for more information.` | 先归一化 |
| 把 `rng` 当成种子 | 以为调 `choice` 时要传 seed | 种子只给 `default_rng`，`choice` 只认对象 |
| 函数里写 `np.random.seed(42)` | B 份假数据一模一样 | 用外部传入的 `rng` |
| 直接传 pandas Series | 返回 ndarray，索引没了 | 先 `.to_numpy()` |
| 忘了写 `replace=False` | 抽出的位置会重复，缺失数可能凑不够 m | 明确写出来 |

### 3.4 `np.diff()` 用 `uint8` 存差分 → 下溢成 255

| 输入数组 | `np.diff` 输出 | 输出 dtype | 结论 |
| --- | --- | --- | --- |
| `[True, False]` | `[True]` | `bool` | **不报错，但丢方向** |
| `[False, True]` | `[True]` | `bool` | 同上——`0→1` 与 `1→0` 都变成 `True` |
| `[1, 0]`（`uint8`） | `[255]` | `uint8` | **下溢回绕**，`−1` 存不下 |
| `[1, 0]`（`int8`） | `[-1]` | `int8` | 正确 |
| `[1.0, nan, 0.0]` | `[nan, nan]` | `float64` | `NaN` 会扩散 |
| `[0, 1, 1, 0]`（默认） | `[1, 0, -1]` | `int64` | 保持输入 dtype |

三条要注意的：

**① bool 能跑，是 `np.diff` 的特判，不是 numpy 允许布尔减法**

```python
a = np.array([True, False])
b = np.array([False, True])
a - b               # TypeError: numpy boolean subtract ... is not supported
np.subtract(a, b)   # 同样 TypeError
np.diff(a)          # 正常返回 [True]    ← np.diff 内部换了实现
```

所以：**`np.diff` 能吃 bool，但你手写 `M[1:] - M[:-1]` 会直接崩。** 而且 bool 版 diff 只有 `True/False`，看不出是 `0→1` 还是 `1→0`，想打印差分过程就丢了信息。

**② `uint8` 的下溢是静默错误**

`0 − 1` 在 `uint8` 里回绕成 `255`。对 `count_nonzero` 而言「255 非零」，**结果碰巧不受影响**；但只要哪天改成 `d.sum()` 或想看具体值，就会拿到 254 而不是 −1。别用 `uint8` 存带符号差分。

**③ 为什么选 `int8`**

| dtype | 字节 | 能存 `−1` 吗 | 15 万行占用 |
| --- | --- | --- | --- |
| `bool` | 1 | 不能（丢方向） | 约 150 KB |
| `uint8` | 1 | 不能（回绕 255） | 约 150 KB |
| **`int8`** | **1** | **能** | **约 150 KB** |
| `int64`（默认） | 8 | 能 | 约 1.2 MB |

`int8` 范围 −128~127，存 `−1/0/1` 绰绰有余，又和 `bool`/`uint8` 一样只占 1 字节。

### 3.5 `np.diff()` 与 `Series.diff()`：首元素 `NaN` 让游程多 1

| 坑 | 现象 | 正确做法 |
| --- | --- | --- |
| 用 `s.diff()` 代替 `np.diff` | 首元素 `NaN` 被当成断点，`R` 凭空多 1 | 用 `np.diff`，它天然返回 n−1 项 |
| 手写 `M[1:] - M[:-1]` 且 `M` 是 bool | `TypeError: numpy boolean subtract ...` | 先 `astype(np.int8)` |
| 用 `uint8` 存差分 | `0−1` 回绕成 `255`，看具体值时错 | 用 `int8` |
| 想原地修改 `to_numpy()` 的结果 | `ValueError: assignment destination is read-only` | 用 `to_numpy(copy=True)` |
| 先 `sort_values()` 再算游程 | 位置顺序被改，测的已不是原始行序 | 全程保持原表行序，不排序 |
| 数组里含 `NaN` | `count_nonzero` 把 `NaN` 算成非零 | 数据源用 `isnull()`，本身不含 `NaN` |

---

### 3.6 `append()`：往列表里 append 字典，不会变成行索引

- **错误理解**：`records.append({...})` 之后，字典的键会自动成为 DataFrame 的行索引。
- **正确机制**（三步拆开看）：
  1. `list.append(dict)` 只是往 **Python 列表**里追加一个元素（这个元素恰好是字典），此时还没有 DataFrame，更谈不上索引。
  2. `pd.DataFrame(records)` 把"列表中的每个字典"当作**一条记录**，字典的**键对齐成列名**，列表顺序成为行位置（默认 0, 1, 2…）。
  3. 真正让变量名变成行索引的，是后面显式的 `set_index('变量')`。
- 三种常见构造方向要分清：

| 写法                                             | 键的角色                                 | 结果                   |
| ------------------------------------------------ | ---------------------------------------- | ---------------------- |
| `pd.DataFrame([{'a':1,'b':2}, {'a':3,'b':4}])` | 键 = **列名**                      | 两行两列，索引默认 0/1 |
| `pd.DataFrame({'r1':{'a':1}, 'r2':{'a':2}})`   | 外层键 = **行索引**，内层键 = 列名 | 两行一列               |
| `pd.Series({'a':1, 'b':2})`                    | 键 = **行索引**                    | 一维序列               |

- 记忆口诀：**"列表装字典 → 键做列；字典套字典 → 外层键做行"**。想让某个字段当索引，最稳的写法是 `set_index`，意图明确、不怕记错方向。
- 边界情况：`records` 为空时 `pd.DataFrame([])` 没有 `'变量'` 这一列，`.set_index('变量')` 会抛 `KeyError`，函数复用到空表前要留意。

### 3.7 `plt` 画缺失位置图：y 轴用行号而不是常数 0

**两种画法对比**

```python
# 现在这么画：y 恒为 0 → 所有点落在一条水平线上
plt.scatter(miss_pos, np.zeros_like(miss_pos), s=2, alpha=0.3)

# 若把 y 也设成缺失位置 → 所有点落在 y = x 这条 45° 斜线上
plt.scatter(miss_pos, miss_pos)
```

**本质：数据只有一维，画布却有两个维度**

散点图的价值是"用两个轴分别表达两个不同的变量"。这里手上只有"缺失行号"这一个变量：

| 写法           | x 轴 | y 轴                  | 信息量                       |
| -------------- | ---- | --------------------- | ---------------------------- |
| `zeros_like` | 行号 | 常数 0（不承载信息）  | 一维 → 诚实降维成条带       |
| `miss_pos`   | 行号 | 行号（与 x 完全相同） | 仍是一维 → 重复编码，零新增 |

**为什么 y = x 那种画法没有意义**

| 代价       | 说明                                                                                   |
| ---------- | -------------------------------------------------------------------------------------- |
| 浪费画布   | 对角线只占一条斜线，两侧全是空白，为"假二维"多付了一整块面积                           |
| 密度更难读 | 人眼对水平间距敏感、对斜向间距不敏感；同一份疏密信息，斜着看更吃力                     |
| 制造伪相关 | 变量自己和自己做散点，相关系数必然 `r = 1.000`，图上看着"完美线性"，其实什么也没证明 |

**注意："所有点落在一条直线上"本身不是缺点**

数据本来就只有一维，图就该只有一维。这种画法有现成名字：

| 叫法                                       | 说明                                           |
| ------------------------------------------ | ---------------------------------------------- |
| 条带图 / rug plot                          | 一维数据在坐标轴上的"刻度痕"                   |
| `plt.eventplot(miss_pos, lineoffsets=0)` | matplotlib 专为此设计，语义最直白（详见 2.4） |
| 一维密度图                                 | 配合 `alpha`，重叠越深 = 该段越密            |

真正的问题不是"点在一条线上"，而是**线摆成了斜的**（y = x）：既浪费空间，又暗示了不存在的相关性。

**唯一合理的对角线：Q-Q 图**

Q-Q 图也让点贴着 y = x，但它的 x 是**理论分位数**、y 是**样本分位数**，两个不同的量，y = x 是"完全吻合"的参考基准线。`(miss_pos, miss_pos)` 里 x 与 y 是同一个量，不属于这种情形。

**想让 y 真正有意义怎么办**

y 换成另一个变量（如"缺失行的年龄"），就变成"缺失 vs 另一列"的分析——那是**步骤 7** 的跨列工作，不是步骤 5 的单列位置图。

---

### 3.8 `sns.heatmap`：抽样后的热力图看不出“位置”

**结论**

> 抽样热力图忠实反映"**哪几列在缺、各缺多少**"，但完全丢失"**缺在哪些行**"。

原因：`isna()` 之后的 0/1 矩阵里，随机抽样对**列的缺失比例**是无偏估计，统计上相当准；但每行被抽中的概率与它原来的行号无关，抽样后 y 轴表示的是"第几个被抽中"，**位置索引与视觉位置彻底脱钩**。

**成立的那一半**

- 抽样后每列的缺失比例近似不变（2000 行、缺失率 19.56% → 期望约 391 个深格），所以"大致反映缺失比例"是成立的；
- 但"原本靠前的缺失行"抽完后画在图上的哪个位置完全随机——可能跑到很靠后，**位置索引基本失效**。

**补充一：即使把顺序排回去，位置信息仍然很弱**

```python
sub = train_set.sample(2000, random_state=42).sort_index()   # 顺序还原了
sns.heatmap(sub.isna(), cbar=False, cmap='Blues')            # 但只看得到"筛子"
```

- 抽样率 2000 / 149,391 ≈ **1.3%**，平均 **75 个原始行才留下 1 行**；
- 若真实情况是"第 1 万~第 2 万行集中缺失"，抽完只剩约 133 个点散在这 1 万行的跨度里，看起来仍是一片稀疏散点，而不是连续的深色块。

所以位置信息受损是**两件事叠加**：

| 破坏来源          | 后果                           |
| ----------------- | ------------------------------ |
| 顺序被打乱        | y 轴与原始行号脱钩             |
| 抽稀（只留 1.3%） | 即使排回原序，连续段也被拆成点 |

**补充二：真正看位置就不抽样**

- 步骤 5 那段散点用 `np.where(...)` 取**全量**位置，一个不丢；`alpha` 让重叠处自然变深，等于用透明度编码密度。
- **但要注意像素预算**：15 万行压进 4 英寸（1 pt ≈ 490 行）时，任何散点都会饱和，"精确到行"在这块画布上做不到，只能改用分箱或密度条带（见 2.4）。
- 不抽样直接画 `isna()` 热力图，14 万行会被压成像素级，**自动变成"密度条带图"**，反而能看出粗粒度的大段：

```python
# 只放含缺失的列；14 万行被压成像素，颜色深浅 = 该段缺失密度
sns.heatmap(train_set[['MonthlyIncome', 'NumberOfDependents']].isna(),
            cbar=False, cmap='Blues')
```

**三种看"位置"的方式对照**

| 做法                  | 用到的行         | 能回答什么                                 |
| --------------------- | ---------------- | ------------------------------------------ |
| 全量散点 + `alpha`  | 100%             | 缺失少时可精确到行；缺失多时会饱和         |
| 不抽样热力图          | 100%（像素压缩） | 粗粒度的段 / 带                            |
| 抽样热力图（2000 行） | 1.3%             | 列级比例、列间共现；**不能**看行位置 |

> 一句话：**抽样保住"分布"，破坏"位置"**；而人眼读热力图恰恰依赖相邻性，所以抽样后的"成块"多半只是随机的聚簇，不能当批次效应来读。

---

### 3.9 常见报错 → 病因排查清单

| 现象                                         | 可能原因                                                        | 解决                                                                                 |
| -------------------------------------------- | --------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `No module named 'xxx'`                    | 当前内核环境没装该库                                            | 用当前内核的 `python.exe -m pip install xxx`                                       |
| 装了库但仍报找不到                           | 安装环境与内核不一致                                            | `print(sys.executable)` 核对路径，重新选内核                                       |
| notebook 提示需要 ipykernel                  | 该环境未安装内核组件                                            | 同意安装，或手动 `pip install ipykernel`                                           |
| 输出被截断                                   | 单格输出过大                                                    | 滚动查看 / 调大输出上限 / 减少 print                                                 |
| 中文图例显示方块                             | matplotlib 未配置中文字体                                       | 设置 `plt.rcParams['font.sans-serif'] = ['SimHei']`                                |
| `SettingWithCopyWarning`                   | 对切片赋值，可能未写回原表                                      | 用 `.loc` 明确赋值，或先 `.copy()`                                               |
| `TypeError: 'bool' object is not callable` | 把**属性**当方法调用，如 `s.hasnans()`                  | 去掉括号：`s.hasnans`、`s.shape`、`s.dtypes`、`s.index` 都**不加**括号 |
| `TypeError: 'list' object is not callable` | 往列表收集记录时写成了 `records({...})`                       | 用 `records.append({...})`，最后再 `pd.DataFrame(records)`                       |
| `IndexError: index N is out of bounds`     | 子图只建了 `nrows×4` 个，却按列位置 `axes[fig_count]` 取图 | `nrows=int(np.ceil(m/4))` + `axes = axes.flatten()`                              |
| 函数只返回 1 行                              | `return` 缩进在 `for` 循环内部                              | `return` 退回函数级缩进，放在循环结束之后                                          |
| 表格出现重复/错位数值但**不报错**      | 变量在分支内赋值、在分支外使用，沿用了上一轮的旧值              | 循环开头 `if not 条件: continue`，并把 `append` 放进分支内部                     |

### 3.10 内核与解释器不一致 → `No module named 'xxx'`

| 概念           | 说明                                                                |
| -------------- | ------------------------------------------------------------------- |
| 解释器         | 实际执行 Python 的 `python.exe`，如 `C:\python\python.exe`      |
| 内核（kernel） | notebook 运行时绑定的解释器；Trae 右上角可切换                      |
| `.venv`      | 项目级虚拟环境，只对当前项目生效，推荐用于项目隔离                  |
| 全局环境       | 系统级 Python（如 `C:\python`），所有项目共用                     |
| `ipykernel`  | notebook 运行必需组件；首次运行会提示安装                           |
| `ipywidgets` | tqdm 进度条等交互组件依赖；缺失只会产生 `TqdmWarning`，不影响计算 |

**关键原则**：`pip install` 装到哪个解释器，notebook 的内核就必须选同一个，否则会报 `No module named 'xxx'`。

**验证当前内核**：

```python
import sys
print(sys.executable)
```

输出应与安装依赖时使用的 `python.exe` 路径一致。

**常见提示对照**：

| 提示                                   | 性质             | 处理                                          |
| -------------------------------------- | ---------------- | --------------------------------------------- |
| `No module named 'seaborn'`          | 错误             | 在当前内核对应环境安装 seaborn                |
| `TqdmWarning: IProgress not found`   | 警告             | 安装 `ipywidgets`，或删除未使用的 tqdm 导入 |
| `Output is truncated...`             | 界面提示，非错误 | 点击滚动查看 / 调大输出上限 / 减少打印量      |
| `ERROR: Operation cancelled by user` | 安装被中断       | 重新执行安装命令，过程中不要按 Ctrl+C         |

---

### 3.11 `hasnans()`：属性当成方法调用 → `TypeError: 'bool' object is not callable`

```python
data[i].hasnans()      # TypeError: 'bool' object is not callable
data[i].hasnans        # 正确：hasnans 是属性，返回值已经是布尔
data[i].isna().any()   # 等价写法
```

| 类别 | 例子 | 加括号吗 |
| --- | --- | --- |
| **属性** | `shape`、`dtypes`、`index`、`columns`、`size`、`empty`、`hasnans` | **不加** |
| **方法** | `isna()`、`sum()`、`mean()`、`nunique()`、`skew()`、`dropna()` | **要加** |

看到 `'xxx' object is not callable`，第一反应就是"给属性多加了括号"。

---

### 3.12 `append()` 被当成函数调用 → `TypeError: 'list' object is not callable`

```python
records({...})            # 错：把 list 当函数调
records.append({...})     # 对：append 是列表的方法
```

列表收集三件套：

```python
records = []                      # ① 先建空列表
for ...:
    records.append({...})         # ② 逐条追加字典
df = pd.DataFrame(records)        # ③ 一次转表，字典的键自动变列名
```

- `append` 必须"点"在列表上；写成 `append(records, {...})` 也不行。
- 想让某个字段当索引，转表之后再 `set_index`，不要在追加阶段折腾。

---

### 3.13 `return` 缩进在循环里 → 只返回第一行

```python
def f(items):
    for x in items:
        result = g(x)
        return result      # ← 缩进在 for 里面：第一轮就退出函数

def f(items):
    out = []
    for x in items:
        out.append(g(x))
    return out             # ← 正确：return 比 for 少一级缩进
```

- **不报错**，但只处理了第一个元素，后面的全丢。
- 判据：`return` 的缩进层级必须**比 `for` 少一级**。

---

### 3.14 分支内赋值、分支外使用 → 静默沿用上一轮的旧值

```python
for i in cols:
    if cond_a:
        level = 'A'          # 只在这两个分支里赋值
    elif cond_b:
        level = 'B'
    records.append({'列': i, '等级': level})   # 两个分支都没命中时，用的是上一轮的 level
```

- 最危险的不是 `NameError`，而是**上一列的旧值被复制到这一行**——表看起来有数据，其实全错。
- 两个修法：① 循环开头 `if not cond: continue` 提前排除；② 把使用语句放进分支内部。
- 自检问法：**这个变量有没有可能在某一轮里从未被赋值？** 有，就必须处理。

---

### 3.15 `plt.subplots()` 子图数不够 → `IndexError: index 10 is out of bounds`

```python
fig, axes = plt.subplots(ncols=4, nrows=int(m / 4))   # 11 列时只生成 8 个子图
axes[10]                                              # IndexError: index 10 is out of bounds for axis 0 with size 8
```

- 修法：`nrows=int(np.ceil(m / 4))`，再 `axes = axes.flatten()`。
- `int(m / 4)` 是**向下取整**，m 不是 4 的倍数时一定会少格子。

---

### 3.16 `dropna()`：删的是"任意列有缺失"的整行

```python
data.dropna()                          # 任意一列缺，整行就没了
data[i].dropna()                       # 只按这一列判
data.dropna(subset=['MonthlyIncome'])  # 只按指定列判
```

- 画图或统计时用 `data.dropna()`，会连带丢掉"其他列本来有值"的样本；多列同图时，样本量还会随列变化。
- 只想丢掉"要画那一列"的缺失，用 `data[i].dropna()`。

---

### 3.17 多列共用一个 flag 前，先验证 `any` 与 `all` 的行数相等

```python
m_any = df[cols].isin([96, 98]).any(axis=1).sum()   # 任意一列是哨兵的行数
m_all = df[cols].isin([96, 98]).all(axis=1).sum()   # 三列全是哨兵的行数
```

| 结果 | 含义 | 该怎么做 |
| --- | --- | --- |
| `m_any == m_all` | 三列的哨兵**同批**出现 | 可以合并成**一个** flag |
| `m_any > m_all` | 有的行只有部分列是哨兵 | **必须**一列建一个 flag |

**为什么**：合并后的 flag 只回答"这行有没有"，抹掉了"是哪一列"。如果三列不同批，两行完全不同的人会被记成同一个标记。

```python
# 不同批时：一列一个 flag，信息不丢
for c in cols:
    df[f'flag_{c}'] = df[c].isin([96, 98]).astype(int)
```

**写论文时**：若用了合并 flag，必须同时报告 `m_any` 与 `m_all` 相等，说明"三列同批"这个前提成立。

---

### 3.18 `sns.countplot()`：把 `value_counts().index` 当输入 → 每根柱都是 1

**错误写法**

```python
counts = pd.cut(x, bins=edges).value_counts().sort_index()
sns.countplot(data=counts.index, ax=ax1)    # 本意是画"每箱频数"
```

**实际发生的事（本机实测 seaborn 0.13.2）**

| 传入 | 柱高 | 说明 |
| --- | --- | --- |
| `sns.countplot(data=counts.index)` | 3 根横条，长度都是 1 | Index 被当成纵轴的类别值，每个区间只出现 1 次 |
| `sns.countplot(x=counts.index)` | `[1.0, 1.0, 1.0]` | 同上，只是摆到横轴 |
| `sns.countplot(x=counts)`（传频数本身） | `[1.0, 1.0, 1.0]` | 把"频数"再数一遍：2/3/0 各出现 1 次 |
| `sns.countplot(x=bin_data)`（传分箱后的原始 Categorical） | `[2.0, 3.0]` | 正确：seaborn 自己数 |

**根因**：`countplot` 的语义是"**统计每个取值出现了几次**"，输入必须是**一行一条的原始观测**。`value_counts()` 已经把"数数"做完了；再把它的结果交给 `countplot`，等于让机器去数"结果表里有几行"——每个箱名只出现一次，所以全是 1。

**正确写法（二选一）**

```python
counts.plot.bar(ax=ax1)             # ① 频数已算好 → 直接用 plot.bar
sns.countplot(x=bin_data, ax=ax1)   # ② 只有原始观测 → 交给 countplot 自己数
```

**顺带一个实测差异**：`countplot` 对**空箱不生成柱子**（3 个类别只有 2 个 patch），而 `plot.bar` 会给空箱画一根高度 0 的柱——位置不丢，还能在柱顶标一个"0"。

---

### 3.19 `plot.bar()`：直接对 `pd.cut` 结果调用 → `TypeError: no numeric data to plot`

**错误写法**

```python
bin_data = pd.cut(x, bins=[0, 2, 10, 20])
bin_data.plot.bar()
# TypeError: no numeric data to plot
```

**根因**：`pd.cut` 返回的是 `category` dtype，每格是 `Interval` 对象，没有"柱高"这个数值列可画；`plot.bar` 需要的是"值能当高度"的数值 Series。

**正确写法**

```python
counts = bin_data.value_counts().sort_index()   # 先变成"索引=箱、值=频数"的数值 Series
counts.plot.bar()
```

判据很简单：**调用 `.plot.bar()` 的对象上必须真有数值**。分箱结果先 `value_counts()`，这是从"类别"回到"数字"的唯一一步。

### 3.20 `ecdf()` / `ecdfplot()`：尾端概率是 0，不是 1/n → log 轴上丢掉最极端点

**错误预期**

```python
import numpy as np
from scipy import stats

x = np.array([1, 2, 2, 3, 5])
res = stats.ecdf(x)
res.sf.probabilities          # 末尾是 0.0（期望是 1/len(x)）
```

**现象**：手算 rank 在最大值处给 `1/n`，两个现成接口给 `0`。双对数图上 `y = 0` 在 log 轴无法显示，最极端（最大 x）那个点会消失；对 `sf` 求 `confidence_interval()` 时，最后一点返回 `NaN`，并带一条警告：

> `RuntimeWarning: The confidence interval is undefined at some observations.`

**根因**：`sf = 1 − CDF`，而经验 CDF 是右连续阶梯、最大值处 CDF = 1，所以 `sf` 在最大值处必然 = 0。手算 rank 用的是 `P(X ≥ x)`（`np.arange(n, 0, -1) / n`），最大值 = `1/n`。两者只差最后一个台阶，但「看最极端点」正好靠这个台阶。

**正确写法**

```python
# ① 要数值 / CI：用 ecdf() 的 sf，但知道最后一点为 0
res = stats.ecdf(x)
res.sf.quantiles[:-1], res.sf.probabilities[:-1]

# ② 要画 log-log 且保住最极端点：手算 rank
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

s = pd.Series(x).dropna().sort_values()
n = len(s)
ccdf = np.arange(n, 0, -1) / n      # 最大值 = 1/n
plt.loglog(s.values, ccdf)
```

判据：**图上必须出现最极端（最大 x）那个点时，不要直接用 `complementary=True` 或 `ecdf().sf` 的最后一个概率。**

---

### 3.21 `pd.crosstab()`：索引有重复标签 → `cannot reindex on an axis with duplicate labels`

**错误写法**

```python
# 第一列是目标变量 0/1，被当成了行号 → 索引全是重复的 0 和 1
df = pd.read_csv('train.csv', index_col=0)
pd.crosstab(df['MonthlyIncome'].isna(), df['flag_DR'])
```

**原始报错**

```text
ValueError: cannot reindex on an axis with duplicate labels
```

**根因**：`crosstab` 内部会先 `DataFrame(data, index=common_idx)`，对不同索引的 Series 做 `reindex` 对齐；索引一旦有重复标签，`reindex` 无法一一对应，直接抛错。这和 `NaN`、和列内容都无关，纯粹是索引问题。

**正确写法**（二选一）

```python
# 方案 1：读入时不要指定 index_col，让索引是唯一的 RangeIndex
df = pd.read_csv('train.csv')

# 方案 2：按位置取值，彻底绕开索引对齐
df2 = pd.DataFrame({'a': df['MonthlyIncome'].to_numpy(), 'b': df['flag_DR'].to_numpy()})
pd.crosstab(df2['a'].isna(), df2['b'])
```

本机实测：对重复索引的 Series 调用 `crosstab` 抛上面那行；改用 `to_numpy()` 构造后正常出表。

---

### 3.22 `chi2_contingency()`：某行或某列全 0 → `expected frequencies has a zero element`

**错误写法**

```python
# DebtRatio 本身没有缺失，整行「缺失」都是 0
tab = missing_flag_table(df['DebtRatio'], df['flag_DR'])
chi2_contingency(tab)
```

**原始报错**

```text
ValueError: The internally computed table of expected frequencies has a zero element at (np.int64(0), np.int64(0)).
```

**根因**：期望频数 = 行合计 × 列合计 ÷ 总数。某一行（或列）合计为 0，该行所有期望频数就都是 0，卡方统计量里要除以 0，公式失效。

**正确写法**：先检查，再决定

```python
if (tab.values.sum(axis=0) == 0).any() or (tab.values.sum(axis=1) == 0).any():
    raise ValueError('列联表存在全 0 的行或列，无法做卡方检验')
```

多数情况下全 0 不是数据问题，而是**配对错了**：第一个参数必须是「有缺失的那一列」，第二个才是「异常 flag」。改对配对即可。

---

### 3.23 `pd.crosstab()`：`rownames` / `colnames` 长度不等于轴层数 → `AssertionError`

**错误写法**

```python
# 把「轴名 + 取值标签 + 合计名」一起塞进了 rownames / colnames
pd.crosstab(
    df['MonthlyIncome'].isna(),
    df['NumberOfDependents'].isna(),
    margins=True,
    rownames=['MonthlyIncome', '不缺失', '缺失', '总和'],
    colnames=['NumberOfDependents', '不缺失', '缺失', '总和'],
)
```

**原始报错**

```text
AssertionError: arrays and names must have the same length
```

**根因**：`rownames` / `colnames` 是给**索引轴**命名的，不是给每一个取值贴标签。它们的长度必须等于该轴的**层数**：

- 两个 Series 做 `crosstab`，行轴、列轴各只有 **1 层** → 两个参数各只能给 **1 个名字**；
- `margins=True` 不会增加层数，只在同一层里多加一个取值 `All`；
- 给 4 个名字，长度对不上，pandas 直接断言失败。

四个容易混的东西：

| 想改什么 | 用什么 |
| --- | --- |
| 轴的名字（左上角表头） | `rownames` / `colnames`，各 1 个 |
| 行 / 列的取值标签（`False` / `True`） | `.rename(index=..., columns=...)` |
| 合计行列的名字（默认 `All`） | `margins_name` |
| 行 / 列顺序 | `.reindex(...)` |

**正确写法**

```python
tab = pd.crosstab(
    df['MonthlyIncome'].isna(),
    df['NumberOfDependents'].isna(),
    margins=True,
    margins_name='总和',              # 合计行列改名，默认 All
    rownames=['MonthlyIncome'],       # 行轴 1 层 → 1 个名字
    colnames=['NumberOfDependents'],  # 列轴 1 层 → 1 个名字
).rename(
    index={False: '不缺失', True: '缺失'},     # 只改取值标签，不改顺序
    columns={False: '不缺失', True: '缺失'},
)
```

本机实测（pandas 3.0.6，用 4 行小数据）：

```text
NumberOfDependents  不缺失  缺失  总和
MonthlyIncome
不缺失                   2   0   2
缺失                    1   1   2
总和                    3   1   4
```

- `rename` 只改标签、不改顺序；`crosstab` 默认按取值升序，布尔就是 `False → True`，正好是「不缺失 → 缺失」。
- 不设 `margins_name` 时合计标签是 `All`，而 `rename` 不会动它，表里会留一个英文 `All`。

---

### 3.24 `all()` 缺失：把 Series 直接放进 `if` → `ValueError: The truth value of a Series is ambiguous`

**错误写法**（本机实测 Python 3.14.4 / pandas 3.0.6）：

```python
s = pd.Series([True, False])
if s:                 # 少了一步归约
    print('通过')
```

原始报错：

```text
ValueError: The truth value of a Series is ambiguous. Use a.empty, a.bool(), a.item(), a.any() or a.all().
```

**根因**：`if` 需要一个**单个**布尔值，而 Series 是一串布尔。pandas 不替你猜该用「全都成立」还是「有一个就成立」，所以直接抛错。常见于比较方法链的末尾——`s.eq(1)` 产出的是掩码，不是结论。

**正确写法**：

```python
if s.eq(1).all():     # 全都等于 1
    ...
if s.eq(1).any():     # 至少有一个等于 1
    ...
```

| 想要的判断 | 该补哪一步 |
| --- | --- |
| 所有元素都满足 | `.all()` |
| 至少一个满足 | `.any()` |
| 满足条件的有几个 | `.sum()` |
| 满足条件的占比 | `.mean()` |

**注意**：DataFrame 的 `.all()` 默认逐列归约，返回的仍是 Series；要单个布尔得写 `.all().all()`（见 `all()` 条）。

### 3.25 `rename()` 用 `inplace=True` 接方法链 → `AttributeError: 'NoneType' object has no attribute 'head'`

**错误写法**（本机实测 Python 3.14.4 / pandas 3.0.6）：

```python
df = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})
df.rename(columns={'a': 'A'}, inplace=True).head()   # 想把改名结果接着往下用
```

原始报错：

```text
AttributeError: 'NoneType' object has no attribute 'head'
```

**根因**：`inplace=True` 的函数按约定返回 `None`（改动已落在原对象上），而不是新对象；后面再接任何方法都会打在 `None` 上。实测 `ret = d2.rename(columns={'a': 'A'}, inplace=True)` 得到 `ret is None`，而 `d2.columns` 已经变成 `['A', 'b']`——**改是改了，只是没给你返回值**。

**正确写法**：

```python
# 写法一：不写 inplace，接住返回值（推荐，可继续方法链）
out = df.rename(columns={'a': 'A'}).head()

# 写法二：确实要原地改，就分两句，别接链式
df.rename(columns={'a': 'A'}, inplace=True)
out = df.head()
```

| 想要 | 该怎么写 |
| --- | --- |
| 接着做别的操作 | 省略 `inplace`，用返回的新对象 |
| 原地改且不留原对象 | 单独一句，后面重新引用 `df` |

**注意**：`inplace=True` 已经把原对象改掉了，报错发生在改名之后，所以不要以为「报错了就什么都没发生」。

### 3.26 `clip()` / `quantile()`：数据里混着 `inf` → q99 变 `nan`，截断静默失效

**错误写法**：

```python
s = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 50, 100.0, np.nan, np.inf])
q99 = s.quantile(0.99)
# RuntimeWarning: invalid value encountered in subtract
# q99 = nan

capped = s.clip(upper=q99)     # 一个值都没截，原样返回
# [1.0, 2.0, ..., 100.0, nan, inf]
```

**根因**：`quantile` 默认线性插值，插值公式里出现 `inf - inf`，结果 `nan`；`clip(upper=nan)` 的边界是 `nan`，而 `x > nan` 恒为 `False`，所以没有任何值被替换，也不抛异常。

**正确写法**：先查 `inf`，再决定是剔、是标 flag、还是归成 NaN，最后才取分位。

```python
n_inf = np.isinf(s).sum()                        # 先数：有几条是 inf
s_clean = s.replace([np.inf, -np.inf], np.nan)   # 视业务决定：inf 归缺失，或单独打 flag
q99 = s_clean.quantile(0.99)                     # 99.01，能算出正常数
capped = s_clean.clip(upper=q99)                 # 截断才真的生效
```

**自检**：截完先看 `capped.max() == q99`；不相等就回查 `q99` 是不是 `nan`。

## 更新记录

| 日期       | 更新内容 |
| ---------- | -------- |
| 2026-10-25 | 由 `Credits_EDA_知识整理.md` 的第三章拆分独立成文 |
| 2026-10-27 | 新增「`to_numpy()` 与 `np.diff`」「`rng.choice`」两节 |
| 2026-10-28 | 新增「`replace`：按值替换」一节 |
| 2026-10-28 | **按三大类重构全文**：原 `3.1–3.17` 的编年式结构改为「一、基础代码知识（35 个函数/方法）/ 二、重要功能实现（6 个功能）/ 三、易错要点提示（10 个错误）」；正文块原样搬迁，仅重排标题与顺序；删除项目专属内容（原 3.6 本项目三个批量函数、原 3.10 `original_missingFeature_distribute` 复盘、原 3.11 阈值 10→20 的项目影响、原 3.17「本项目里的用法」、待补充清单）；编号重新从 1.x / 2.x / 3.x 起算 |
| 2026-10-28 | 从原 `original_missingFeature_distribute` 复盘里挑出 6 条通用错误，新增「三、易错要点提示」3.11–3.16：`hasnans()` 属性当方法调、`append()` 当函数调、`return` 缩进在循环内、分支内赋值分支外使用、`plt.subplots()` 子图数不够、`dropna()` 默认删整行；同时新增 `.codebuddy/rules/code-knowledge/RULE.mdc` 约束本文件的整理格式 |
| 2026-10-28 | 「一、基础代码知识」改为**按库分组**：五个 `### 1.x` 库（matplotlib / numpy / pandas / scipy / seaborn，按库名字母序），组内函数改为 `####`，按**函数名首字母**升序、忽略 `pd.`/`np.`/`plt.`/`sns.`/`rng.`/`Series.` 前缀，无英文名的「布尔索引」排在该组末尾；函数内部的原子小节统一降为 `#####`；同步更新 `.codebuddy/rules/code-knowledge/RULE.mdc` |
| 2026-10-28 | 「一、基础代码知识 / pandas」新增两节：`any()`（axis=0/1 归并方向、与 `all` 的分工、为何常配 `isin` 用）、`isin()`（同形状布尔、精确匹配与 dtype、`NaN` 返回 False、三种常见组合）；「三、易错要点提示」新增 3.17：多列共用一个 flag 前必须验证 `any` 与 `all` 的行数相等 |
| 2026-10-28 | 「一、基础代码知识 / pandas」新增 `cut()`：签名与 8 个参数、`bins` 四种形态（整数 / 自定义 / 带 `np.inf` / 复用边界）、`right` 的开闭、`labels=False` 与 `cat.codes`、`retbins` 跨集复用、三个注意、与 `qcut` / `np.digitize` 的分工 |
| 2026-10-28 | 「一、基础代码知识 / pandas」的 `cut()` 补「返回值长什么样」：四种输入的返回类型、打印样式的三处含义、`pd.Interval` 的 `left/right/closed`、`cat.codes` 与 `labels=False`、未使用箱与 `observed=True` |
| 2026-10-28 | 「一、基础代码知识 / seaborn」新增 `countplot()` 独立小节（置于组首）：参数表、返回 `Axes`、`ax.bar_label` 标柱数字（含 `hue` 时循环 `containers`）、四个常用套路、四个注意；原合并小节改名为 `histplot()` 与 `boxplot()`，移除重复的 countplot 行 |
| 2026-10-29 | 「一、基础代码知识 / pandas」在 `nunique()` 与 `quantile()` 之间新增 `plot.bar()`：签名、参数默认值本机实测（`figsize` 6.4×4.8、`width` 0.5、`rot` 90）、返回值 `Axes`、`bar_label` 两种标注法、三种输入对照、四个注意（`ax` + `figsize` 会改整张图、重复调用共用同一 `Axes`、索引顺序决定柱序、不直接吃 `pd.cut` 结果）；「一 / seaborn」`countplot()` 补一条输入边界提示指向 3.18 |
| 2026-10-29 | 「二、重要功能实现」新增 2.7 连续列分箱频数柱状图：四步链条、通用函数（含占比标签与 `logy`）、五种画法选型表、六个边界条件（空箱保留、`right` 丢首值、`np.inf`、索引未排序、缺失被丢、长尾需对数轴） |
| 2026-10-29 | 「三、易错要点提示」新增 3.18（`countplot` 喂 `value_counts().index` → 每根柱都是 1，四种输入实测对比）与 3.19（`plot.bar` 直接对 `pd.cut` 结果调用 → `TypeError: no numeric data to plot`） |
| 2026-10-29 | 「一、基础代码知识 / pandas」在 `set_option()` 与 `to_numpy()` 之间新增 `shift()`：签名与 4 个参数、7 条本机实测（默认补 NaN 且 int→float、`shift(0)` 保 dtype、`fill_value` 保 int64、`periods ≥ 长度` 全空）、方向对照表、`axis=1` 的列平移、`freq` 移索引及三类日期索引限制、`groupby.shift()` 组内平移、与 `diff` / `np.diff` / `np.roll` 的分工表、六个坑 |
| 2026-10-31 | 同步《Credits_EDA_EDA知识框架.md》2.x 编号顺延：2.4 第八节 → 2.5 第八节（`var / mean ≡ 2` 所在的卡方小节引用，仅改编号） |
| 2026-10-31 | 「一、基础代码知识 / scipy」新增 `ecdf()`（经验 CDF/CCDF 对象：参数与返回、evaluate、CI、plot、本机实测）与 `sf()` / `logsf()`（理论分布 CCDF、sf ≠ 1 − cdf 的实测、GPD 用法）；「一 / seaborn」新增 `sns.ecdfplot()`（签名与参数表、complementary、log_scale、实测轴刻度与台阶、三个注意）；「三、易错要点提示」新增 3.20（两个接口尾端概率为 0、log 轴丢点、CI 的 NaN 警告与手算 rank 修正） |
| 2026-10-31 | 框架文档新增 2.2「尾部形状概述」后 2.x 整体顺延：本文件里指向框架 2.5 第八节的交叉引用同步改为 2.6 第八节 |
| 2026-11-03 | 「一、基础代码知识 / scipy」的 `chi2_contingency()` 补五个 `#####` 层：返回值对象与四个字段（`expected_freq` 不是 `expected`）、`lambda_='log-likelihood'`、先看 `expected.min()` 再决定卡方 / `fisher_exact`、与 `crosstab` 配合的 `dropna` / `normalize` / `margins` 及布尔行序 `[False, True]`、输入可直接传 DataFrame；「二、重要功能实现」新增 2.8「缺失 × 异常 2×2 检验」七步链条与 `missing_flag_table()` 函数、五条边界；「三、易错要点提示」新增 3.21（`crosstab` 重复索引报 `cannot reindex on an axis with duplicate labels`）与 3.22（某行/列全 0 报 `expected frequencies has a zero element`）；实测环境 SciPy 1.18.1 / pandas 3.0.6 |
| 2026-11-05 | 同步《Credits_EDA_EDA知识框架.md》2.x 编号顺延：框架新增 2.4「尾部分布、极值理论与 GPD」，原 2.4~2.15 顺延为 2.5~2.16；本文件 1.1 scipy 中「2.6 第八节」同步改为「2.7 第八节」（`var / mean ≡ 2` 所在的卡方小节引用，仅改编号） |
| 2026-11-05 | 知识文档拆分为四件套：《Credits_EDA_EDA知识框架.md》的「二、EDA 统计原理」（2.1~2.16）拆出为《Credits_EDA_EDA统计原理.md》；本文件头部文件清单与三处跨文件引用同步改为指向统计原理文件（2.1 一处、2.7 第八节一处、1.4 的 5.3 后「数学依据」一处） |
| 2026-11-09 | 「二、重要功能实现」新增 2.9~2.12，承接《Credits_EDA_EDA知识框架.md》删除的 `python` 代码块：2.9 缺失机制的模型检验（其余特征 → logistic → AUC）、2.10 基线冻结与视图复现（`copy` / `to_pickle` / 指纹校验）、2.11 训练集 `fit` / 测试集 `transform`（`SimpleImputer`）、2.12 尾部断档扫描（`gap_scan`）；均按「问题 + 函数拼装 + 代码 + 选型边界」组织 |
| 2026-11-09 | 「一、基础代码知识 / pandas」在 `pd.concat()` 与 `cut()` 之间新增 `pd.crosstab()`：作用与返回值、8 个参数表、`normalize` 三种口径（`index` / `columns` / `all` 均附实测）、`margins` 边际合计、`values` + `aggfunc` 会改变表的性质、空组合默认补 0（澄清 `dropna` 管的是「整列全 NaN」而不是空组合）、与 `groupby` 的等价关系、四条边界；实测环境 pandas 3.0.6；指向 2.3（缺失结构可视化）、3.21（重复索引报错）与框架 1.4 的 5.3（嵌套检查） |
| 2026-11-09 | 「三、易错要点提示」新增 3.23：`pd.crosstab()` 的 `rownames` / `colnames` 长度必须等于轴层数，给多了报 `AssertionError: arrays and names must have the same length`；附四个易混概念的对照表（轴名 / 取值标签 / 合计名 / 顺序）、正确写法（`margins_name` + `.rename`）与 pandas 3.0.6 实测输出 |
| 2026-11-10 | 「一 / pandas」按函数名首字母新增 `all()`（置于 `agg()` 与 `any()` 之间）与 `eq()`（置于 `duplicated()` 与 `groupby()` 之间）两节：均含最小可运行代码、参数与返回值表、本机实测输出（Python 3.14.4 / pandas 3.0.6 / numpy 2.5.4）、坑与记忆点；「二」新增 2.13 判断多列是否逐行一致（`isna` + `nunique(axis=1)` + `eq` + `all`，含三种写法选型与边界）；「三」新增 3.24 少了 `all()` 直接 `if` Series → `ValueError`；新增编号 2.13 / 3.24，其余编号不变；一 的函数节无编号 |
| 2026-11-10 | 「一 / pandas」按函数名首字母在 `pd.read_csv()` 与 `replace()` 之间新增 `rename()`：最小可运行代码、8 项参数与返回值表、本机实测输出（含 `errors` 默认静默、位置参数落在 `axis=0`、Series 标量改 `name`、MultiIndex 的 `level`）、与 `set_axis` / `add_prefix` / `rename_axis` 分工表、三个坑与记忆点；「三」新增 3.25 `rename(inplace=True)` 接方法链 → `AttributeError`；实测环境 Python 3.14.4 / pandas 3.0.6；新增编号 3.25，其余编号不变，一 的函数节无编号 |
| 2026-11-10 | 「一 / scipy」按函数名首字母在 `ecdf()` 与 `power_divergence()` 之间新增 `mannwhitneyu()`：最小可运行代码、6 项参数与返回值表、本机实测输出（含 `alternative` 三档、`method` 两档、大样本模拟下 p 显著但 CLES ≈ 0.495）、五个坑与记忆点；实测环境 Python 3.14.4 / scipy 1.18.1 / numpy 2.5.4；统计原理指向《Credits_EDA_EDA统计原理.md》2.18；一 的函数节无编号，二 / 三 编号不变 |
| 2026-11-11 | 「二、重要功能实现」新增 2.14「缺失列之间的嵌套检查：2×2 中文合计表 + 两向条件概率」：`nesting_check()` 函数（输入两列名 + 数据，自动识别旗帜列 0/1 与 NaN 列、按位置 `to_numpy` 对齐、`reindex` 补 0 防退化、先算两向条件概率再补中文合计行列），与 2.8（缺失 × 异常卡方检验）的分工、五条边界（重复索引 / 某类缺 0 / 旗帜列误判 / 合计行列不进分母 / 中文标签顺序反）；本机实测输出（Python 3.14.4 / pandas 3.0.6 / numpy 2.5.4）仅演示格式，判读指《Credits_EDA_EDA知识框架.md》1.6 |
| 2026-11-11 | 「一、基础代码知识」按库名字母序在 seaborn 之后新增 **1.6 statsmodels**（8 节，组内按函数名首字母）：`sm.add_constant()`（`has_constant` / `prepend`、幂等、常数项永远第一列、numpy 输入返回 ndarray）、`conf_int()`（返回 DataFrame、OR 区间要整表 `np.exp`、z 区间而非 t 区间）、`get_margeff()`（`at` / `method` / `dummy`、`margeff` 不含截距所以比 `params` 短一位）、`sm.Logit()`（两段式、`fit` 的 `disp` / `method` / `maxiter`、`mle_retvals`）、`smf.logit()`（公式接口自动加 `Intercept`、`C()` 哑变量、与 `sm.Logit` 系数一致）、`params` 四件套（含 OR 与区间表）、`predict()`（0.15 签名 `which='mean'`、线性预测走 `model.predict(..., which='linear')`、sigmoid 一致性）、`summary()`（只有 2 个 tables、`Pseudo R-squ.` / `LL-Null` / `LLR p-value` 读法、伪 R² 复算）；「二、重要功能实现」末尾新增 **2.15 逻辑回归的完整实现**（六步流程、完整代码、实测系数表、结果四步读法、与 sklearn `C=np.inf` 等价性实测 6.78e-07、八条边界与坑、完全分离实测）；同时修改 2.9，明确「只求 AUC 用 sklearn、要显著性用 statsmodels」的分工并指向 2.15；实测环境 Python 3.14.4 / statsmodels 0.15.0 / scikit-learn 1.9.1 / pandas 3.0.6 / numpy 2.5.4；新增编号 1.6 与 2.15，其余编号不变 |
| 2026-11-11 | 修改 1.6 的 `LogitResults.predict()`：新增「参数与返回值」表（`exog` 列数须等于 `params` 个数、传 `None` 回退训练矩阵、`Series` 与 `ndarray` 的差异）；新增 `##### exog 是「X + 常数项」，不是常数项`（`X` / `Xc['const']` / `Xc` / `params` 四者形状对照、`Xc @ params` 再 sigmoid 的手搓等价与 `np.allclose` 为 True、`const` 只为承载截距）；实测补 `res.predict()` 等价于 `res.predict(Xc)`；新增「换到测试集时」写法（`Xte[X.columns]` 对齐列序 + `has_constant='add'`）；「三个坑」扩为「五个坑」表，补两条实测报错原文（传 4 列 `X` 与只传 `const` 均为 `shapes ... not aligned`）；记忆点重写。实测环境 Python 3.14.4 / statsmodels 0.15.0 / pandas 3.0.6 / numpy 2.5.4，数据 `train_EDAstep1-6.csv` 149390 行；一 的函数节无编号，二 / 三 编号不变 |
| 2026-11-11 | 「一 / pandas」按函数名首字母在 `any()` 与 `pd.concat()` 之间新增 `clip()`：最小可运行代码、参数与返回值表、`clip` / `where` / `mask` / `np.where` 四种写法分工表（NaN 是否保留、能否一次写上下界）、本机实测（q99 = 99.01、截断后 max = 99.01、NaN 原样保留）、两个注意与记忆点；「三」新增 3.26：`clip()` / `quantile()` 遇 `inf` → q99 变 `nan`、截断静默失效（RuntimeWarning 原文、根因 `inf - inf`、先 `np.isinf` 再 `replace` 的正确写法与自检）；实测环境 Python 3.14.4 / pandas 3.0.6 / numpy 2.5.4；一 的函数节无编号，三 编号顺延一位 |
| 2026-11-11 | 「二、重要功能实现」新增 2.16「按条件批量改值」：`replace` 只认值不认条件 → `loc` 三段式（单列 / 多列同值 / 多列逐行不同 / 整行）、造新列一路（`np.where` / `np.select` / `mask` / `where` / `clip`）、9 行选型表（改不改原表、NaN 命运、能否多列）、8 条边界（链式赋值报 `ChainedAssignmentError`、int 列赋浮点报 `TypeError`、Series 按索引对齐而 ndarray 按位置、一维 list 是一行模板、`where` 吞 NaN 等）；「一 / pandas」的 `clip()` 删去「四种写法分工」表，改为一句指向 2.16，避免同一内容两处重复；本机实测 Python 3.14.4 / pandas 3.0.6 / numpy 2.5.4；新增编号 2.16，一 与三 编号不变 |
| 2026-11-12 | 「一、基础代码知识」新增 **1.6 sklearn**（原 1.6 statsmodels 顺延为 **1.7**，保持库名字母序）：`roc_auc_score()` 一节（最小可运行代码、参数与返回表、内部四步、400 行模拟实测 `0.7029611274`、三个边界（NaN / 单一类别 / 原始列可直接传）、记忆点指向 2.17）；「二、重要功能实现」新增 **2.17 单变量 AUC 的两种算法**：两条路线对照表（A 几何 `roc_auc_score` / B 代数 `mannwhitneyu` 除 `n₁n₀`）、本项目 10 变量完整对账代码（同一批 `dropna`）、五场景选型表、四条边界（缺失口径 / `bad` 放第一参数 / `alternative` 只改 p 值 / 空组报错）、本机一致性实测（连续 `0.7029611274` 差 `1.11e-16`、大量并列 `0.8860103627` 差 `0.0`）、产出字段（`auc` / `n_auc` / `mono` / `auc_lo` / `auc_hi`）；修改 1.4 的 `mannwhitneyu()` 记忆点，补「`alternative` 只改 `pvalue`、不改 `statistic`（本机三档实测 `statistic` 均为 `5.0`，p 为 `0.9` / `0.2` / `0.4`）」与指向 2.17 的指针；实测环境 Python 3.14.4 / scikit-learn 1.9.1 / scipy 1.18.1 / numpy 2.5.4；新增编号 1.6 与 2.17，statsmodels 由 1.6 顺延为 1.7，一 的函数节无编号、三 编号不变 |
| 2026-11-17 | 「一 / pandas」按函数名首字母在 `isnull() + sum()` 与 `mean()` 之间新增 `map()`：最小可运行代码、参数与返回值表（`arg` 三形态 / `na_action` / 返回新 Series / 索引用原列）、本机实测 9 条（`map(tag())` 报 `TypeError`、NaN 走末支、dict 缺键得 `nan`、`map` 与 `apply` 结果全等）、四个要点（传对象不传调用 / 顺序即语义 / 左闭右开 / dict 缺键）、选型表与记忆点；实测环境 Python 3.14.4 / pandas 3.0.6 / numpy 2.5.4；一 的函数节无编号，二 / 三 编号不变 |
| 2026-11-17 | 「一 / numpy」按函数名首字母在 `np.histogram()` 与 `np.issubdtype()` 之间新增 `rng.integers()`：最小可运行代码、参数与返回值表（`low` / `high` / `size` / `dtype` / `endpoint` 与三种返回形态）、本机实测 12 条（半开区间取不到上界、`endpoint=True` 后上界出现、`integers(0, 1)` 全为 0、`low == high` 报 `ValueError: high <= 0`、`dtype=np.int8` 上界 300 报 `high is out of bounds for int8`、同种子逐位一致）、有放回抽 n 个的唯一值占比实测 0.6325、五个要点（开区间 / 单参数语义 / `endpoint` 改概率 / `size=None` 返回标量 / 无放回不能用它）、与 `np.random.randint` 的三行差别表、`idx` 花式索引写法与记忆点；实测环境 numpy 2.5.4；1.1~1.7 库编号不变，一 的函数节无编号、二 / 三 编号不变 |
| 2026-11-17 | 「二、重要功能实现」末尾新增 **2.18 有放回 / 无放回的随机抽样**：六行函数分工表（`choice(replace=False)` / `permutation(n)[:m]` / `integers(0,n,n)` / `choice(n,n)` / `df.sample` 两支）、关键代码（`idx` 同时切 `X` 与 `y`）、`replace` 六层对照表（池子 / 独立性 / 被抽中次数 / 多项 vs 超几何 / 方差 `m·p(1−p)` 与 `(N−m)/(N−1)` 修正 / 抽 n 个的唯一值约 `0.632n`）、「管位置不管值」示例（`['a','a','b']` 无放回仍可能出 `['a','a']`）、四场景选型表（置换 / bootstrap / K 折 / 抽样试验）、六条边界（超量报 `ValueError: Cannot take a larger sample than population when replace is False`、`integers` 传 `replace` 报 `TypeError`、默认有放回的静默错误、无放回配 `p` 合法、`size` 省略返回标量、`df.sample` 报错文本带引号）、本机实测 8 条（`choice(1000,200)` 跑 1000 次零重复、`choice(100,20)` 与 `integers(0,100,20)` 同种子逐位相同、`integers(0,100000,100000)` 唯一值 `63269` 占 `0.6327`、`['a','a','b']` 无放回 200 次出 `('a','a')` 72 次、`df.sample(20, replace=True)` 只 19 个不同索引）、`replace` 参数 / `df.replace()` 方法 / `inplace` 参数的四行防混表与记忆点；实测环境 Python 3.14.4 / numpy 2.5.4 / pandas 3.0.6；新增编号 2.18，2.1~2.17 与三 编号不变 |
| 2026-11-17 | 「二、重要功能实现」2.18 之后新增 **2.19 两张表是否描述同一件事：`assert` + `set`**：问题场景（`BIN_SPEC` 给人读、`CUT_PLAN` 给机器跑，改一处忘另一处不报错）、四段拼装（`set(dict)` 取键 / `set(Series)` 取值 / `==` / `assert`）、`set()` 对四类对象各取什么（字典取键、Series 取值、字符串拆字符）、三种比较写法对照（直接 `==` 返回逐元素布尔、`list ==` 受顺序影响、`set ==` 只比成员）、`assert` 三坑（括号变元组恒真并触发 `SyntaxWarning: assertion is always true`、消息是错误文本、`python -O` 整条删除所以不能当业务校验）、能抓 / 抓不到清单（漏项、多项、拼错能抓；顺序不同不报；重复行抓不到，需另用 `duplicated().any()`）、`==` 与 `^` 的失败信息差别及差集方向、本机实测 10 条、记忆点；实测环境 Python 3.14.4 / pandas 3.0.6；新增编号 2.19，2.1~2.18 与三 编号不变 |
| 2026-11-17 | 把 2-2 的 `assign_bins()` 拆散归档，不进第二部分，只按函数名首字母补进第一部分的五处：一 / numpy 在 `np.histogram()` 与 `np.issubdtype()` 之间新增 `np.inf`（`np.isinf`、分箱封两端、`[a, inf)` 装不住 `inf` 本身、只能在首尾、指向 3.26）；一 / pandas 在 `any()` 与 `clip()` 之间新增 `astype()`（五种目标类型、缺失转 int 报 `IntCastingNaNError`、小数转 int 向 0 截断、pandas 3.x 的 `astype(str)` 保留缺失不再变 `'nan'`、分箱前统一 float 的理由）；在 `drop()` 与 `duplicated()` 之间新增 `dropna()`（五参数表、3 行数据的四种删法实测、只对 Series 用不动原表、与 `fillna` 分工、指向 3.16）；在 `plot.bar()` 与 `quantile()` 之间新增 `qcut()`（与 `cut` 的分工、`duplicates='drop'` 静默降级、`retbins` 二元组返回、第一箱左端点微调实测 `(0.999, 3.0]`、先筛样本再算分位再 `cut` 的三行写法、边界不可跨期复用）；`布尔索引` 节补掩码赋值（等号左右两种用途、Series 按标签 / ndarray 按位置、`SettingWithCopyWarning` 与 `df.loc` 写法、实测 `[0.0, 1.0, 99.0]`）；本机实测 Python 3.14.4 / pandas 3.0.6 / numpy 2.5.4；一 的函数节仍无编号，二 / 三 未改动，2.19 已存在故不重复 |
| 2026-11-17 | 「一 / pandas」修订两节，均未新增编号：`agg()` 补 `size` 与 `count` 分水岭表（数行数 vs 数非缺失、`['y']` 是给 `sum` 用的、`y=[1.0, nan]` 时 2 对 1）、命名聚合的两种位置（已选列的 `agg(n='size')` 与未选列的 `agg(n=('y','size'))`，输出列名相同）、`agg` 里的字符串是方法名不是列名（写错抛 `AttributeError` 不静默取空）、字典形式 `agg({'y': 'sum'})` 与列表多级列名；`groupby()` 补「只排队不算数」（单独出现无结果，计算发生在 `size()` / `agg()` 等之后）、九个常用聚合方法速查表（`size` / `count` / `sum` / `mean` / `median` / `nunique` / `agg` / `transform` / `filter`）、`sort` 默认升序与 `sort=False` 按首次出现、空箱不出现所以 `len(g)` 等于实际箱数、`as_index=False` 让分组键退回成列、结果索引 dtype 跟随分组键（`astype(float)` 后是 `float64`，刻度带小数点）；原 `transform` / `apply` 对照表与三步机制、两个坑均保留；一 的函数节无编号，二 / 三 未改动 |
| 2026-11-17 | 「二、重要功能实现」2.19 之后新增 **2.20 数曲线的拐点：`np.diff` + `np.sign` 两次差分法**：问题场景（WOE 单调性不能靠肉眼，直接数非零差会误判两类情形）、`count_turns()` 四步分解表（`diff` 求变化量 / `sign` 三态 / 布尔索引去 0 / 再 `diff` 数变向）、调用侧 `w = w[:-1]` 剔除缺失箱的写法与 `mono` 标签分支、「为什么必须两次 `diff`」三行反例表（`[1,3,4]` 与 `[1,2,2,3]` 各误报 2 个）、七例逐级手推表（含 `[1,1,1]` 走 `len(s) < 2` 分支）、`len(s) < 2` 挡住的三种输入、五条边界（NaN 因 `nan != 0` 为真而过滤不掉会虚增拐点、全程持平被打成「单调↓」、单箱方向无意义、浮点小差异不影响、`int()` 防 `np.int64` 外泄）、与 2.5 游程计数的五维分工表（数断点 vs 数掉头）、不用状态机的理由、记忆点；本节为手推验证，未跑脚本；新增编号 2.20，2.1~2.19 与三 编号不变 |
