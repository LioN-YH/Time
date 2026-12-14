# ViERA 同窗指标复算和尾部贡献

日志日期：2026-12-14 01:42:00 CST

## 目的

复算两批正式指标，厘清极值本身和方法间差额能否由同一批窗口解释。

## 背景

既有汇总中存在多个模型、多个 sample_set 和不同的 seed 聚合口径。把 275k 整体混合表当成 75k 测试表，或先平均预测再评估，都会改变含义。

## 操作

沿用同日恢复日志中的 D、P。从仓库根用 nohup setsid bash "$D/scripts/run.sh" metrics 后台运行，脚本使用 quito 环境。进程组 627182 完成，日志、状态和 PID 见 D/logs/metrics.*。读取两份测试 manifest、三种子权重、冻结基线记录和独立恢复的五专家预测，从 float32 数组按专家轴加权，沿 48 步平均，最后按 sample_key 聚合三种子。核对单窗、分层、总表，按 MAE 和 MSE 分别降序，同时计算共同窗口和样本构成。

## 结果

逐窗指标与两个系统各自的历史记录全部精确相等。全批 ViERA 中等规模 0.394336 / 2.008546，大规模 0.413558 / 182.771166。大规模按 MAE 与 MSE 各取前 750 窗，交集 529。MAE 前 750 窗含 HIGH_LOW_LOW 355 窗，贡献 99.7184% 平方误差，却只贡献 0.6825% 的 TimeFuse 减 ViERA 净 MSE 差额。TimeFuse 最大两窗贡献差额的 99.2215%。D/array_checks.csv、historical_checks.csv、method_comparison.csv、gap_decomposition.csv 与 error_contribution_by_*.csv 保存依据。

## 结论

误差规模与方法差额由不同的尾部窗口主导。不同方法的比较应固定窗口掩码，且不得把敏感性分析当作新测试结果。

## 下一步方案

逐点查重，核实异常真实值、预测漂移及路由配置的各自影响。
