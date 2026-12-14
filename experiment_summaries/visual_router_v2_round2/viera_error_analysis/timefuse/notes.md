# TimeFuse 冻结预测回收与交叉核对

下述绝对路径的共同前缀为 `<run_outputs>/`。权重回收只读历史 CSV。后续得分分解另读冻结参数和现有统计特征缓存，无重新训练或视觉特征提取。该基线是仓库的 TimeFuse-style 单层 fusor，采用 17 维时序统计特征。它训练于原 9,350,520 个 vali 窗口，seed 16、epoch 1。其训练预算与 ViERA P0 有别，应限定为既有检查点的同窗比较。

- 从 `2026-06-22_visual_router_v2_round2_p0_spatial_panel_mainline/inputs/p0_sample_manifest.csv` 取 `pilot_test`，按 `order_index` 升序。
- 对 `2026-06-18_stage1_timefuse_fusor_full_scale_gpu23/timefuse_fusor_predictions.csv` 原有 13,924,650 行逐行按 `sample_key` 命中，检查集合、唯一性、配置、split、数据集、item、channel、窗口位置、权重范围及其 argmax 与保存的硬选择。源目录的 `metadata.json`、`command.sh`、`summary.md` 及 `checkpoints/latest_checkpoint_index.json` 提供模型、训练样本量、随机种子与轮次依据。
- 目标汇总为 `2026-06-24_p0_275k_spatial_timefuse_statistical_comparison/p0_275k_sample_set_comparison.csv` 和同目录 `p0_275k_sample_set_tsf_cell_comparison.csv` 的 `timefuse_style_raw_soft_fusion`、`pilot_test`。这两份汇总来自同一模型在 P0 子集的单独冻结评估。残差定义为原逐窗记录均值减去目标值。

## 代码与精度

代码以论文提交 `a9e8eefe` 下的 `visual_router_experiments/stage1_vali_test_router/` 为准。

- `fusion_utils.py` 第 28、105–127 行定义专家顺序与线性层 softmax。顺序为 DLinear、PatchTST、CrossFormer、ES、NaiveForecaster（SNaive）。`stage1_timefuse_fusor_streaming_reader.py` 第 633–662 行按相同顺序堆叠 float32 预测并检查共享真值、形状和有限性。
- `train_timefuse_fusor_streaming.py` 第 751–754、903–956 行使用标准化特征推断五个权重，单窗按专家轴加权求和，再以 float32 对 48 步求平均绝对误差和平均平方误差，逐项写出原权重和误差。这里的特征标准化只针对 fusor 的输入。
- `compare_p0_275k_spatial_timefuse_statistical.py` 第 356–365、433–453、750–785 行读取相同模型的 `latest_timefuse_fusor.pt`，广播批量权重后沿专家轴求和，逐窗评价。第 130–163 行以 float64 汇总窗口。不同批次的浮点运算可能有末位差异，汇总吻合本身不能证明两轮推理逐权重完全相同。
- `weights.csv` 保留历史逐窗记录，写出前用 pandas 的 `float_precision='round_trip'` 解码并验证权重可精确还原为 float32。用 float32 读回权重并融合缓存可复现历史计算。无需对这些权重再次做 softmax 或重新归一化。

## 同一冻结模型的两组样本

第一次调用抽取 `pilot_test` 的 75,000 个唯一键，身份列全数相符，权重和与 1 的最大绝对偏差为 1.724×10⁻⁷。MAE 0.535220292863、MSE 568.502401052308。对比独立 P0 汇总，相差 −4.62×10⁻¹⁰ 和 −1.51×10⁻⁹。八个特征组的 MAE 和 MSE 最大绝对偏差分别为 5.17×10⁻⁹ 以内和 1.05×10⁻⁷ 以内，详见 `summary_check.csv`。

第二次调用同一脚本，附加 `--medium`，改用 `2026-06-22_visual_router_v2_round2_expanded_samples/round2_test_expanded_sample_keys.csv`。15,000 个唯一键全部通过相同的身份及权重校验，权重和与 1 的最大绝对偏差为 1.985×10⁻⁷ 以内，`weights_medium.csv` 中 MAE 0.411915020507、MSE 2.062939835681。两个集合相交 79 键，原始五权重及两指标逐项相同。固定 TimeFuse 模型后，两组 MSE 相差 275.58 倍，说明测试样本构成足以造成大幅波动。该对照不能精确估计 ViERA 自身的训练差异。

## 冻结线性层分解

`scripts/trace_timefuse_gate.py` 读取 `2026-06-15_stage1_96_48_s_full_scale/timefuse_feature_cache_full_scale_launcher/shards/sample_shard_*_of_0064/feature_cache.csv` 和上述 TimeFuse 检查点。按键提取原有 17 维特征，以检查点中的 StandardScaler 参数处理 float32 特征，再以 float64 累加线性得分并计算 softmax 复核。该计算是针对已保存参数的诊断核验，不改变用于误差比较的原始 float32 权重。

按每个子集的 **TimeFuse MSE** 独立排序，选前 20 个窗口。对每窗用 softmax 前线性得分最高专家 A 与次高专家 B 作差，分解为偏置差与 17 项之和。单项等于标准化特征值 z 乘以两模型在该特征上的系数差。各项连同系数和缩放参数见 `gate_top_features.csv`，每窗只加一次偏置差。相同阈值下的样本数和平方误差占比见 `gate_check.csv`。其中 `max_equals_one` 指最大权重在 float32 记录中等于 1，`one_hot` 还要求另外四项严格等于零。线性得分差只能解释固定输入下的门控计算，特征之间可能相关，不能把某个分项直接解释为独立因果效应或另一个模型的有效性证据。

两组窗口共 89,921 个不同键，能在 64 个原数值特征分片中逐条唯一匹配。75k 和 15k 复核权重的最大绝对偏差分别为 1.68×10⁻⁶ 和 8.49×10⁻⁷ 以内，两组最大权重专家均无错位。75k 中 33 个窗口的最大权重等于 1，其中严格单一权重共 13 个，11 个完全落在 PatchTST 上。这 11 个窗口贡献 68.1141% 的 TimeFuse 总平方误差。15k 中 5 个窗口最大权重等于 1，没有严格单一权重窗口。

对 75k 中 TimeFuse MSE 最高的两个窗口（Quito-Min、item 4308、channel 4），两者贡献了 67.3222% 的 TimeFuse 平方误差。这两窗中 PatchTST 的权重均为 1，其他四项均为 0。第二高的线性得分都来自 SNaive，具体得分差如下。

| window_index | 历史 1e-5 个数 | 训练段缩放后的历史最小值 | 最小值特征 z | 最小值对得分差贡献 | 谱密度均值对得分差贡献 | 加入其余项及偏置后的总差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 146 | 2 | −12371.747 | −15240.893 | +12257.885 | −5996.821 | 4317.465 |
| 1251 | 1 | −12371.747 | −15240.893 | +12257.885 | −3030.307 | 8968.911 |

`scripts/check_timefuse_inputs.py` 从复原的 `raw/windows.npz` 中只使用 96 步历史，独立验证 40 窗的均值、最值、标准差及谱密度均值，转为 float32 后与特征分片逐项相同，见 `gate_inputs_check.csv`。`build_timefuse_feature_cache_from_manifest.py` 第 326–351、387–393 行可见，`frequency_mean` 是 SciPy 周期图谱密度的均值。本次 40 窗实测其等于窗口总体方差乘以 96/49。两窗该项很大，但在上述分解中抵消了部分分差。最小值项对 PatchTST 与 SNaive 的得分差贡献最大且为正。两窗总分差足以使 softmax 小权重在浮点数中下溢为 0。均无非有限权重，单纯提高计算精度也难改变这两个窗口的实质分配。
