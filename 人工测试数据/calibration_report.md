# 校准报告 · 模拟演示数据

> 由 `build_renewal_demo.py` 自动生成；p 值全部由 `stat_agent` 计算，未做任何硬编码。

## 1. 选定参数

| 参数 | 值 |
| --- | --- |
| `lesson_delta` | 0.14 |
| `sat_mean1` | 7.6 |
| `sat_gap` | 0.085 |
| `sat_shape0` | 8.0 |
| `spend_base_gap` | -2.0 |
| `spend_ext_count` | 4 |
| `spend_ext_multiple` | 30.0 |
| `spend_dup_scale` | 1.14 |
| `income_gap` | 80.0 |
| `income_rate0` | 0.025 |

## 2. 数据概况

- 行数：6000（含 40 行完全重复），列数：14
- 目标 `renewed`：1 有 1240 行，0 有 4760 行
- `satisfaction_score` 缺失 1610 行：续报组 63/1240，未续报组 1547/4760
- 满意度：续报组均值 7.619，未续报组均值 7.529；未续报组中位数比均值高 0.171

## 3. 实测 p 值

| 变量 | 口径 | p 值 | 目标带 |
| --- | --- | --- | --- |
| `lesson_count_30d` | Welch t | 0.0783 | (0.06, 0.09) |
| `lesson_count_30d` | Student t | 0.0765 | (0.06, 0.09) |
| `lesson_count_30d` | 置换检验 | 0.0719 | (0.06, 0.09) |
| `satisfaction_score` | 移除缺失 | 0.0250 | (0.02, 0.045) |
| `satisfaction_score` | 组内均值填充 | 0.0095 | < 移除缺失 |
| `satisfaction_score` | 组内中位数填充 | 0.2687 | (0.15, 0.35) |
| `satisfaction_score` | 组内经验分布填充 | 0.0444 | ≈ 移除缺失 |
| `monthly_spend` | 保留离群 | 0.0444 | (0.02, 0.045) |
| `monthly_spend` | 1%–99% 缩尾 | 0.4630 | > 0.20 |
| `monthly_spend` | IQR 剔除 | 0.6748 | > 0.10 |
| `monthly_spend` | 去重后 | 0.0518 | (0.05, 0.15) |
| `tenure_months` | 12 种组合最大值 | 0.0000 | < 0.001 |
| `ticket_count_90d` | 12 种组合最小值 | 0.3776 | > 0.30 |
| `declared_income` | 哨兵关闭 | 0.0083 | (0.001, 0.02) |
| `declared_income` | 哨兵开启 | 0.6977 | > 0.30 |

## 4. 校准过程记录

- lesson 轴：delta=0.14，p={'welch': 0.0783, 'student': 0.0765, 'permutation': 0.0719}
- satisfaction 轴：gap=0.085 shape0=8.0，p_remove=0.0250 p_median=0.2687 p_mean=0.0095
- spend 轴：base_gap=-2.0 ext=4×30.0 dup_scale=1.14，p_keep=0.0444 p_winsor=0.4630 p_iqr=0.6748 p_dedup=0.0518
- income 轴：gap=80.0 rate0=0.025，p_off=0.0083 p_on=0.6977

## 5. 校验结果

- 全部目标带通过。

## 6. 使用提醒

- 这是为演示口径敏感性而构造的模拟数据，不代表任何真实总体。
- 演示顺序建议：`lesson_count_30d` 拖 α → `satisfaction_score` 换缺失口径 → `monthly_spend` 换离群口径 → `declared_income` 开关哨兵 → 切去重看 A_i。
