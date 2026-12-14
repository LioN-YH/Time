# 数据字典与复核说明

## 只用仓库即可做的检查

从当前目录运行以下命令。第一项仅需标准库。第二项通过仓库里的小型 CSV 重绘论文初稿的三张图，在本机使用 quito 环境、NumPy、pandas、Matplotlib 和 Noto Sans CJK。

```bash
python3 scripts/verify.py
/home/shiyuhong/application/miniconda3/envs/quito/bin/python -B scripts/figures.py
```

- [windows/](windows/README.md) 共 36 个 CSV。中等规模 6 个分片，大规模 30 个分片，每个 2,500 行，按各批 MSE 排名。样本标签由文件名区分。第一个文件适合读极端个案，均值和分位数需要合并该批所有分片。标识区分了测试集、数据集、item、channel 与起报步。分位数使用线性插值。
- [thesis/data/descriptive.csv](thesis/data/descriptive.csv) 的 n 为原始批量，exclude 是按 ViERA MSE 排名前置排除的窗口数，剩余 n−exclude 个窗口的统计量才是所在行的结果。两批最高 1% 的阈值不同。两种排序各自的前 750 表已裁去每个种子的冗余列，完整的案例权重见 [cases](cases/README.md)。
- [method_comparison.csv](method_comparison.csv) 中 top_MAE、rest_MAE 为按 ViERA MAE 排名的前 1% 与补集，top_MSE、rest_MSE 同理。tf_top_MSE 与 tf_rest_MSE 则依据 TimeFuse。both_rest 表示双方 MSE 前 1% 并集的补集。V_topK、T_topK、gain_topK 分别按 ViERA MSE、TimeFuse MSE 和基线减 ViERA 的 MSE 差额降序取 K 个。Oracle 按 MAE 最小的单专家计两项误差。BestMSE 是按 MSE 另选的参考，Uniform 是等权平均。Oracle 使用未来信息，不作为可部署模型。
- [thesis/data/same_mask.csv](thesis/data/same_mask.csv) 的 n 为保留的窗口数。v、t 分别代表 ViERA 和 TimeFuse。mae_gain、mse_gain 是以基线为分母的相对改善率。net_gap_share 是保留键上逐窗 MSE 差值之和除以整批的差值之和，可能小于零或大于 1。se_share、ae_share 分别以本方法的平方误差和、绝对误差和为分母。份额 1 表示 100%。
- [main_event_overlap.csv](main_event_overlap.csv) 和 top_points 系列表中 n 是相应时间点在该批未来区间内的出现次数，other_n 为另一批次数。时间点键为 dataset_name、item_id、channel_id、utc，时间按照数据卡的 UTC 规则解释。position 为原序列零基行号，example_step 为从 1 起算的预测步。top_channels.csv 为各批贡献前 100 条序列。全体通道的份额可通过分片中的 sample_key 提取前三个序列标识后重算。
- [cross/summary.csv](cross/summary.csv) 的 train 和 test 分别代表所用的冻结模型与被评价的样本集，M、L 指中等与大规模实验。对角线为原实验复现，交叉项为后续诊断。两组训练窗口数分别为 30,000 和 150,000，固定 TimeFuse 使用 9,350,520 个 vali 窗口。原始 6 月 22 日表和 24 日对比表对种子标准差分别用 ddof=1 和 0，均值仅有舍入差异。

## 远程资料与本地原始实验的边界

[report.md](report.md) 为原始诊断的仓库阅读版，[thesis/ViERA_section.md](thesis/ViERA_section.md) 为单独的论文初稿。两者的图表编号互相独立。代码审查和子目录 notes.md 记录服务器核验过程。原文件中的本机前缀已缩写为 `<run_outputs>`、`<Quito>` 和 `<workspace>`。大数组、全体逐点 Parquet、完整单种子权重、旧检查点和完整预测缓存均保留在原服务器。复核程序重新计算 90,000 行聚合指标、七个案例的逐步损失和异常覆盖表，无法仅凭仓库重新执行所有原模型前向或检查每个原始值。

[sources.json](sources.json) 记录导出过程所读本地文件的 SHA-256。哈希对应导出前输入，裁列或分片后的文件内容不同。在原服务器上，以下命令可从已有复核结果重新导出数据表与 PNG，输出路径必须尚未创建。手工撰写的分析和阅读索引单独保存在仓库。

```bash
R=/data2/syh/Time/run_outputs
/home/shiyuhong/application/miniconda3/envs/quito/bin/python -B scripts/export_tables.py \
  --diagnosis "$R/2026-12-14_visual_router_v2_viera_error_diagnosis" \
  --chapter "$R/2026-12-14_visual_router_v2_viera_thesis_section" \
  --out "$(mktemp -d)/tables"
```
