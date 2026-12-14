# ViERA 评价链路与抽样口径审查

审查日期为 2026-12-14。这里给出能从源码、配置、已有运行元数据和结果表核对的事实。实际数组与原序列的逐行验证、极端窗口归因及适用范围见 [报告](report.md)。仅凭源码不能证明所有运行时数组都正确。

## 目录与版本

- 仓库 `LioN-YH/Time` 的 HEAD 为 `a9e8eefe3a2159b1b86adfe091e1eeeeed5be256`。以下不带目录的项目脚本均在 `visual_router_experiments/stage1_vali_test_router/`，`common/` 指 `visual_router_experiments/common/`。行号按工作区文本给出。
- 比较 HEAD 与现有工作区差异，`visual_router_v2_round1_training.py` 和 `time_router/io/prediction_array_io.py` 新增可选的 mmap 打开器，`train_visual_router_online_streaming.py` 新增 SQLite 只读打开选项。HEAD 中融合和评价核心为 `visual_router_v2_round1_training.py:403–416`，当前为 405–418，数学操作相同。工作区另有 12 月全量流式训练入口改动。这里核对的是 6 月两次子集实验及其缓存。
- `Q/` 指 `<Quito>/`。这是本地依赖，其代码和数据不能单靠主仓库提交号锁定。以下按实际文件审查。路径占位符见仓库资料目录的 README。外部共同根目录为 `<run_outputs>/`，下文省略此根。全候选缓存父目录记为 `F/`，对应 `2026-06-15_stage1_96_48_s_full_scale/prediction_cache_full_scale_launcher/`。

## 1. 原始数据与评价空间

已查 `F/shards/{专家}/sample_shard_0000_of_0064/metadata.json` 的五个配置路径，均为 `Q/outputs/{基线}/{模型}/96_48_S/seed_16/EVALUATE/ver_0/config.yaml`。基线和模型分别为 `default_baseline/{dlinear,patchtst,crossformer}` 与 `statistical_baseline/{es,snaive}`。把各配置开头到换行加 `model:` 之前的字节取 SHA-256，五份摘要前 16 位均为 `6c6e139c2d9ba25d`，对应相同数据配置。逐项检查可见 `seq_len=96`、`decoder_label_len=48`、`forecast_horizon=48`、`features=S`、`normalize=true`、`global_test_point=2023-07-28 00:00:00`。

1. `Q/quito/datasets.py:367–425` 把目标列 ind_1 前置，按 item 和时间排序后重排为“item × 时间 × 变量”。以首个 item 的全局测试分界时刻的零基行号为 L。代码假设同数据集各 item 等长且共用时间网格。`Q/quito/config/data.py:112–115` 的 `test=False` 分支实际令验证长度为 `int(0.2*L)`，训练长度为 `L-int(0.2*L)`。直接用全序列长度乘 0.7 复原会出错。
2. 对每个 item、每个通道分别在训练前缀上计算均值 μ、总体标准差 σ，取 `s = σ + 1e-8`，整条序列使用 `z = (v − μ)/s`。该实现直接执行这一变换。这里给标准差加上极小常数。若训练期很稳定、测试期出现大偏移，未来 z 和尺度化平方误差都可能很大。尺度变换在全时间轴切窗前完成。
3. `Q/quito/datasets.py:430–452,265–317` 中 test 保留分界前 96 步作为初始历史，单变量模式把 item 和通道展开。窗口 j 的历史索引为 `[L+j−96,L+j)`，未来为 `[L+j,L+j+48)`，均为左闭右开区间。decoder 的 y 还带历史 48 步，评估只截最后 48 步。实际时间须按同一 item 的原始时间列查回，不能把 j 当作全序列行号。
4. `Q/quito/models/base.py:334–349` 的 `eval_step` 路径输出点预测。`build_prediction_cache_from_manifest.py:612–646` 直接使用模型点预测和 batch 的 y 末 48 步，不使用模型返回的汇总分数。数据集的 `inverse_transform` 在 `Q/quito/datasets.py:334–349` 定义，缓存与两组融合评价路径均未调用。故正式 MAE、MSE 评价的是上述训练段标准化空间。若仅为图示把预测还原到原量纲，应使用各自的 `μ+s·ŷ`，原量纲单窗 MAE 和 MSE 分别对应标准化误差乘 s、s²，不能用一个全局常数还原汇总数值。

## 2. 五专家、缓存与连接键

- 在三个深度模型的第 0 号 shard 的 manifest 首条记录中，DLinear、PatchTST、CrossFormer 均指向 seed 16 的 `best_epoch=4_step=184130_MAE=…` checkpoint，文件名末尾依次为 0.356、0.383、0.388。`Q/quito/config/model.py:160,199,368` 里三者默认启用 RevIN，三个评估 YAML 未覆盖。见 `Q/quito/models/dlinear.py:110`、`patchtst.py:629,644,658,673`、`crossformer.py:170` 和公共 `base.py:480–491`。神经模型先在标准化历史 z 上减去 96 步均值，用 `sqrt(var(z,ddof=0)+1e−5)` 相除，前向后乘回这个分母并加回均值。PatchTST 内层开关关闭，见 `patchtst.py:55–57`。此处局部反变换恢复到输入 z 空间。
- 统计模型走 `Q/quito/models/base.py:497–507`。ES 的默认趋势与季节项为 None，见 `config/model.py:433–440`、`models/es.py:24–29,44–66`。它对输入历史调用 sktime 的指数平滑，代码抑制警告，因此现有结果不能证明每一次内部求解均无优化警告。SNaive 对应 NaiveForecaster，`snaive` 评估 YAML 第 32–34 行和 `models/naive.py:53–64` 指定取最近 6 步循环 8 次。该恒等式可直接验证历史、通道和时点是否对齐。两者直接处理 z 历史。
- `build_full_scale_sample_manifest.py:272–312` 分数据集、item、通道和窗口穷举。`build_prediction_cache_from_manifest.py:517–530,558–646` 以 split、dataset、item 查找列表，用 `channel_id*len_per_channel + window_index` 取无打乱子集，重建并检查 sample_key。第 192–218 行用路径与各自零基行号写 packed 数组。第 265–300 行及 `common/prediction_cache_schema.py:96–116` 在相同形状的 float32 预测和真值上对每个窗口分别计算平均绝对、平均平方误差。
- `F/merged_cache_validation/2026-06-16_011835_full_integrity_validation_compact_retry/integrity_summary.json` 记载 23,275,170 个唯一键、116,375,850 条五专家记录、`packed_npy_v1`、`passed=true`。这是过去的 manifest 和数组头检查，不足以单独验证每个数值。
- `train_visual_router_v2_round2_layout_film.py:252–269` 复用子集索引，`train_visual_router_online_streaming.py:453–484,542–555` 按 `(sample_key,model_name)` 查找并保存真值和预测各自的路径、行号。`visual_router_v2_round1_training.py:187–233` 使用请求的 key 顺序重新排列查询结果，核对记录数和各专家真值逐元素一致，将预测堆叠在第 1 轴。`time_router/io/prediction_array_io.py:91–153` 负责按路径分组、行号边界检查和恢复请求顺序。不能按两份 CSV 的相同行号直接相减。

## 3. 图像和权重的标准化

1. 已检查两次实验相应的六份 `tasks/spatial_panel_3view_seed*/task_metadata.json`，均为 `film_mean_patch_aux`，两组特征元数据使用 224 像素、`revin_aux`、clip=5、`hf_vit_0_5`。`build_visual_router_v2_round2_layout_features.py:207–241,497–507` 校验 key，按通道和窗口起点只取 x 的 96 步。没有读未来 y 作为制图输入。
2. `common/pseudo_imageization.py:23,64–98` 用 96 步历史的总体标准差并将其下限设为 1e−6。`common/round2_layout_registry.py:447–468,204–230` 在这条历史上构造折线、首选周期折叠、FFT 功率三个水平分区。`build_visual_router_v2_round2_layout_features.py:356–382` 对像素做编码器输入归一化，取 `hidden[:,1:,:].mean(dim=1)`，排除 CLS。
3. `visual_router_v2_features.py:94–126` 从历史窗口另算均值、对数标准差、最小值、最大值、极差、截断比例，辅助特征中的标准差下限也是 1e−6。`train_visual_router_v2_round2_layout_film.py:294–327,388–405,451–475` 核对特征 key 顺序，分别在训练集拟合视觉和辅助特征的 StandardScaler，测试时复用。
4. `train_visual_router_v2_round1_film.py:207–215,323–346,383–397` 从辅助特征给出 γ、β，对视觉隐藏层执行 `h*(1+γ)+β`，再从 logits 得到五维 softmax。训练损失用预测组合的 SmoothL1 和专家 MAE 目标分布的 KL。推理的网络输入只有上述两类特征，oracle 供训练监督或事后对照。历史标准差过小可能经特征影响路由权重，却没有直接用它去除以预测残差。只看权重变化也无法隔离图像与辅助特征各自的因果贡献。

## 4. 样本来源和分组

两次抽样均读取 `F/oracle_labels_full_scale_2026-06-16/window_oracle_labels.parquet` 和 `F/tsf_enrichment_full_scale_2026-06-16/sample_tsf_enrichment.parquet`。P0 抽样元数据记载自然 test 候选为 13,924,650 个。

|测试批次|抽样及元数据依据|对应路由训练、选择、诊断窗口数|
|---|---|---|
|75,000 个 pilot_test|`2026-06-20_visual_router_v2_pilot_samples/sample_set_metadata.json` 和 P0 的 `inputs/p0_sample_manifest.metadata.json`。按种子 20260620 和 sample_key 的稳定哈希从 test 取最小的 75,000 个。|150,000、30,000、20,000|
|15,000 个 round2_test_expanded|`2026-06-21_visual_router_v2_round2_small_samples/` 与 `2026-06-22_visual_router_v2_round2_expanded_samples/` 下的 sample metadata。保留 20260621 哈希选出的 5,000 个 small test，排除全部 small 键后，再按 20260622 补 10,000 个 test。|30,000、10,000、10,000|

`build_visual_router_v2_pilot_samples.py:178–205,236–287` 在 oracle 表只取 `metric=mae` 的行，按 `hash_pandas_object(str(seed)+"::"+sample_key,index=False)` 选样。此处 MAE 是行类型，排序键为哈希值。`build_visual_router_v2_round2_small_samples.py:475–501` 复用这一逻辑，`build_visual_router_v2_round2_expanded_samples.py:188–216,530–561` 保留 small 并补齐。只有 vali 诊断集按 oracle 专家平衡，测试集按自然窗口抽样，均不保证各 item 等权。协议保证 small 在 expanded 中，未保证 expanded 在 P0 中。相同路由种子 16、17、18 与抽样种子应分别报告。

标签来自 `Q/examples/datasets/cluster_data/item_clusters.csv`。`build_full_scale_tsf_enrichment.py:107–135,190,209` 仅按 item_id 连接。本次核查 1,290 行对应 1,290 个唯一 item_id，按顺序取 trend_strength_val、season_strength_val、forecastability_val，以 0.4 为阈值拼接 HIGH/LOW，1,290 行全部吻合，无恰等于阈值的歧义。项目既有 `experiment_logs/2026-12-08_quitobench_tsf_granularity_check.md` 记录了五变量聚合来源。HIGH_LOW_LOW 的含义仅限 item 级高趋势、低季节性、低可预测性。不可用单窗观察、单通道统计或多级 `*_cat` 字段直接替代。该组平方误差高不单独证明高趋势是误差成因。

## 5. 指标复核和论文表格读法

- `fusion_utils.py:28` 顺序为 DLinear、PatchTST、CrossFormer、ES、NaiveForecaster。`visual_router_v2_round1_training.py:397–422,448–461` 把 float32 权重从 `[B,5]` 扩展到 `[B,5,1,1]`，对 `[B,5,48,1]` 的预测仅沿专家轴加权求和，得到与真值同形状的 `[B,48,1]`。逐窗的 MAE 和 MSE 对余下 48 个标量取算术平均，分别为 `mean(abs(ŷ−z))` 与 `mean((ŷ−z)²)`。hard top-1 另用最大权重专家。raw soft 的 raw 指按直接 softmax 权重融合，不表示原始物理量纲。
- `analyze_visual_router_v2_round2_spatial_panel_strata.py:100–159,177–192,352–403` 先按 key 平均三次指标，再按该 MAE 分位点筛尾部。历史规则为大于等于第 99 百分位，在边界并列时人数可能超过 1%。`experiment_summaries/visual_router_v2_round2/spatial_panel_error_tail_metrics.csv` 第 15 行的基准和被评系统都为 Round2，阈值 2.1558687281608573，实际为 750 窗。第 3 行的基准为 Round1，不能混用。该表没有给出按 MSE 排名的同义结果。三次指标的均值通常不同于三次预测均值的误差。
- 中等规模核对 `2026-06-22_visual_router_v2_round2_expanded_layout_validation/round2_expanded_layout_test_summary.csv`。另在同目录的 `round2_expanded_layout_stratified_summary.csv` 限定 test、spatial、raw soft、`group_name/single_column`，第 1125、1173、1221 行同组各为 2,686 窗，MSE 分别为 5.4713695、5.4304924、5.4721340。大规模对应 `2026-06-22_visual_router_v2_round2_p0_spatial_panel_mainline/round2_p0_spatial_test_summary.csv` 及 `experiment_summaries/visual_router_v2_round2/spatial_panel_strata_metrics.csv` 第 8、20 行。Round1 的 `round1_global_strata_summary.csv` 属于参照方法。
- `compare_p0_275k_spatial_timefuse_statistical.py:433–452,570–581,731–738,790–804` 同样计算加权预测误差。Oracle Top-1 按每窗 MAE 的 `argmin` 取专家，若并列取固定顺序中最早者，其 MSE 取同一专家 MSE。它依赖真实未来，也不保证相对软组合的 MSE 下界。
- `2026-06-24_p0_275k_spatial_timefuse_statistical_comparison/p0_275k_sample_set_seed_aggregated_comparison.csv` 第 39、43 行为 75,000 窗 raw soft，TimeFuse 是 fullscale epoch 1 seed 16，ViERA 是三种子。带 overall 的文件还纳入训练、选择和诊断，不能替代独立测试。两次导出的 ViERA MSE 均值分别为 182.771165595967 和 182.771165679586，偏差小于 1e−7。6 月 22 日的三种子汇总使用样本标准差（`visual_router_v2_round1_training.py:495`，ddof=1）得 0.09288249。独立对 6 月 24 日 `p0_275k_sample_set_comparison.csv` 的三个 raw soft MSE 复算，总体标准差为 0.07583809，与其汇总一致，样本标准差为 0.09288231。若论文列出 ±，应统一定义，单种子不宜报告为多次实验标准差 0。
- 在仓库 docs、experiment_logs 和 experiment_summaries 中未定位到明确标注为论文表 4-5 和表 4-9 的原表。此处能核对的是指定结果及其源表。论文表中若混合以上不同的测试集、方法、Oracle 或标准差定义，需要逐项更正并重新汇总。
