# 五专家冻结回放

2026-12-14 01:38:36 CST 完成。以 [大规模逐窗指标](../windows/README.md) 的三种子平均 ViERA MSE 前 20 窗和 TimeFuse MSE 前 2 窗为准，两者没有交集。选择这 22 窗用于直接复核大误差样本的缓存预测。此项核查不代表对全体 75,000 窗都重做了专家推理。

## 复核结果

实际加载三份历史 MAE-best checkpoint，在 GPU 2（RTX 3090）用 `eval()`、`torch.no_grad()` 做只读前向。原统计专家在 CPU 调用评估接口。不重新训练神经网络或提取视觉特征。用实际 Quito 数据集返回的 x、y 先核对已恢复的历史和缓存未来值，再用模型输出直接对比缓存的 48 步预测。结果按 float32 精确等号统计。

| 模型 | 运行设置 | 相等点数 / 预测点数 | 最大绝对差 |
|---|---|---:|---:|
| DLinear | seed16，epoch=4，step=184130，MAE=0.356 | 1056 / 1056 | 0 |
| PatchTST | seed16，epoch=4，step=184130，MAE=0.383 | 1056 / 1056 | 0 |
| CrossFormer | seed16，epoch=4，step=184130，MAE=0.388 | 1056 / 1056 | 0 |
| ES | 无趋势、无季节项 | 1056 / 1056 | 0 |
| SNaive | 季节周期 6 个时间步 | 1056 / 1056 | 0 |

三份 checkpoint 的 MAE 数值是文件名标记。逐窗明细见 [differences.csv](differences.csv)，本地文件 `sources.json` 保存配置、模型源文件、checkpoint 绝对路径及校验和。本地文件 `predictions.npz` 中 `cache` 和 `replay` 均为 22×5×48，重新加载后全部 5280 点相等。回放表的逐窗 MSE 采用 float64 累加。

## 涉及的尺度与代码

- 项目 `visual_router_experiments/stage1_vali_test_router/build_prediction_cache_from_manifest.py` 第 45–53 行的五个评估配置，与各模型原始输出分片 0000 的 metadata.json 一致，五份配置的 data 部分完全相同。第 492–514 行准备冻结模型，第 576–623 行使用逐 item 的有序批和 `model.eval_step`。本次对深度模型恢复了目标窗对应的完整同片同 item 批次，利用 `build_full_scale_sample_manifest.py` 第 281–316 行按 item、channel、window 依序枚举、64 片轮转，恢复同 item 内相隔 64 的所有扁平索引。统计模型按目标窗合批，每条序列独立计算。
- 以下文件以 `<Quito>/quito/models/` 为根目录。`auto.py:58–65` 和 `base.py:261–283` 负责加载权重。`base.py:182–215,312–378` 构造解码器输入，将历史标签与全零未来拼接，真实未来 48 步仅用于评分。
- `dlinear.py:110`、`patchtst.py:629`、`crossformer.py:170` 的 `use_revin` 实际都为真。按 `base.py:477–491`，输入训练段标准化后的 x，在每个历史窗内减均值、除以 `sqrt(Var(x)+1e−5)`，模型输出再乘回该分母并加均值。由此回到训练段标准化的坐标。PatchTST 内层 `patchtst.py:55` 已关闭额外的 RevIN。这解释了专家内部存在历史窗变换、最终误差仍能与共享的训练段标准化未来值比较的原因。
- `base.py:497–507` 将输入交给统计模型并返回 float32。`es.py:49–66` 使用官方 sktime 指数平滑预测接口，根据每条历史 96 步在预测时临时估计平滑参数。`naive.py:61–64` 重复最近 6 步。两个统计模型都没有持久化 checkpoint。
- 原尺度案例可用 `replay[窗口,专家,:] * scale + center` 还原。4308 号 item 第 4 号通道的 win146、win1251，低值分别落在历史第 1–2 步和历史第 1 步，两窗未来都恒为 384。PatchTST 的原尺度预测范围分别为 214.29–378.75 和 390.85–537.16。ES 与 SNaive 的标准化空间预测在这两窗和真值完全相等。原始单位上看似有限的偏差，在本序列 0.03104 左右的分母下被放大。
