# ViERA 预测误差分布与极端样本分析

本目录为硕士论文第四章《基于视觉表征的时序预测专家集成方法》提供可直接查阅的证据。数据来自 2026 年 6 月的两批 QuitoBench 测试实验，2026 年 12 月 14 日复核。实验基准提交为 [a9e8eef](https://github.com/LioN-YH/Time/tree/a9e8eefe3a2159b1b86adfe091e1eeeeed5be256)。分支为 `exp/visual-router-v2-round2-exploration`。

先读[完整诊断报告](report.md)和[同一样本范围内的比较表](thesis/data/same_mask.csv)，再核对[论文小节初稿及三幅图](thesis/ViERA_section.md)。若要独立分析，直接从[逐窗数据](windows/README.md)、[方法比较](method_comparison.csv)和[案例索引](cases/README.md)开始。表格和图的编号暂按本节独立排列。

## 主要结果

ViERA 对应 `spatial_panel_3view + film_mean_patch_aux + raw_soft_fusion`。单变量输入 96 步，预测 48 步。五专家为 DLinear、PatchTST、CrossFormer、ES、SNaive（NaiveForecaster）。ViERA 对每个种子分别计算各窗 48 步的 MAE 与 MSE，按 sample_key 对齐种子 16、17、18，再取指标均值。TimeFuse 指项目的 TimeFuse-style 单个冻结模型，seed 16、epoch 1。两种方法的训练样本量不同。

| 试验 | 测试集 | 窗口数 | ViERA MAE | ViERA MSE | MSE 中位数 | MSE P99 | 最大单窗 MSE |
|---|---|---:|---:|---:|---:|---:|---:|
| 中等规模 | round2_test_expanded | 15,000 | 0.394336 | 2.008546 | 0.113995 | 9.752887 | 8,562.55 |
| 大规模 | pilot_test | 75,000 | 0.413558 | 182.771166 | 0.114092 | 9.560048 | 9,566,211 |

两批独立抽样的测试窗口只有 79 个共同键，互不包含。固定大规模模型，仅替换测试集，MSE 从 1.985342 升至 182.771166。固定中等规模模型，对应数值为 2.008546 和 390.698902。见[交叉冻结测试](cross/summary.csv)和[抽样重建](sampling_check.csv)。这里没有把包含训练和选择数据的 275k 混合结果当作测试结果。

![逐窗误差与累积贡献](thesis/figures/fig_1_tail.png)

### 为何达到了 182.77

大规模子集中，按 **ViERA MSE** 降序的前三个窗口占全部窗口的 0.004%，贡献 **3.85% 的绝对误差与 97.75% 的平方误差**。其中 4308/ch4/win33 和 win1044 的历史均恒为 384，未来共有四个实测值为 0.00001。21268/ch3/win1830 的历史恒为 134，未来出现 20,157 和 20,166 两个尖峰。上述六点在大规模抽样的未来区间各出现一次，在中等规模同一通道的未来区间均未出现。见[六个真实目标点及覆盖次数](main_event_overlap.csv)。

三个窗口都在 HIGH_LOW_LOW 组，占组内平方误差的 99.19%。该组在 75k 中占窗口的 18.12%，占平方误差的 98.54%。标签按 item 的五个变量汇总，不能把极端个案推论到该组大多数窗口。[八组分解](error_contribution_by_group.csv)和[按序列贡献](error_contribution_by_item.csv)可供核对。

评价尺度使用每个 item 与 channel 的训练段均值和总体标准差，分母为 σ + 10⁻⁸。制图历史窗口的标准差不会直接用于误差评分。UTC 2023-07-28 08:20，两个不同 item 的实测值同为 0.00001，4308 和 10059 的标准化平方误差相差约 1,837 倍，原始平方残差与缩放分母均有影响。同步低值已见于原始文件，尚无证据确定是缺失填补。见[同一时刻对照](thesis/data/matched_clock.csv)、[原序列核查](raw/notes.md)与[代码审查](code_audit.md)。

### 为何两种方法相差 67.85%

| 保留测试窗口 | 数量 | ViERA MAE | TimeFuse MAE | ViERA MSE | TimeFuse MSE | MSE 相对降幅 |
|---|---:|---:|---:|---:|---:|---:|
| 全部 | 75,000 | 0.413558 | 0.535220 | 182.771166 | 568.502401 | 67.85% |
| 排除 TimeFuse 的两个最大 MSE 窗口 | 74,998 | 0.413569 | 0.440489 | 182.776040 | 185.778928 | 1.62% |
| 排除双方各自 MSE 前 1% 的并集 | 74,143 | 0.346019 | 0.363568 | 0.481525 | 0.503574 | 4.38% |
| 排除 4308/ch4 的全部窗口 | 74,978 | 0.395918 | 0.418450 | 11.896677 | 11.374767 | −4.59% |

这里的分母是 **TimeFuse 与 ViERA 的净 MSE 差额**。另外两个窗口 4308/ch4/win146 和 win1251 的未来均恒为 384，TimeFuse 给 PatchTST 权重 1，单窗 MSE 分别为 15,066,664 和 13,637,968，ViERA 主要选择 ES 或 SNaive，误差均为 0。两窗合计解释净差额的 **99.22%**。在 15556/ch2/win3007，ViERA 对 ES 和 SNaive 的高权重则放大了偏差。见[七个案例及各次权重](thesis/data/windows.csv)、[实测与逐步预测](thesis/data/series.csv)、[TimeFuse 得分分解](timefuse/notes.md)。

所有排除方案只作敏感性分析，同一行使用相同样本键。按 ViERA 的 MAE 与 MSE 各取前 750 窗，交集只有 529 窗。MAE 前 750 窗贡献 ViERA 自身平方误差的 99.72%，只贡献方法间净差额的 0.68%。两种分母不可互换。正式表保留全部窗口。现有结果不能证明普遍抗异常、视觉分支的独立因果效果或跨数据集显著性。

## 复核入口

- [统计分布](quantiles.csv) · [同一排序的累计贡献](thesis/data/contributions.csv) · [各方法自己的 MSE 排序](cumulative.csv) · [八种方法与额外对照](method_comparison.csv) · [掩码与净差额](gap_decomposition.csv)
- [ViERA MSE 前 750](top_error_windows.csv) · [ViERA MAE 前 750](top_mae_windows.csv) · [TimeFuse MSE 前 750](top_timefuse_windows.csv) · [按历史形态分组的权重](history_patterns.csv)
- [三种子逐窗复算](array_checks.csv) · [冻结专家回放](replay/notes.md) · [冻结路由器交叉评估](cross/notes.md) · [数据字典与复现说明](reproduce.md)

上述 CSV 可直接浏览。下载本目录后用 Python 3 运行 `python3 scripts/verify.py` 即可复核核心统计和七窗预测，不需要训练环境。

## 数据来源

实测序列摘自 Xue 等人（2026）的 [QuitoBench v20260315](https://huggingface.co/datasets/hq-bench/quitobench)，参见[论文与作者信息](https://arxiv.org/abs/2603.26017)。原数据按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供。本目录对匿名序列选取窗口、还原时刻、标准化并叠加模型预测和误差统计。保留分析所需片段，未上传完整原始数据、模型权重或视觉特征缓存。
