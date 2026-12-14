# ViERA 原始时序、专家缓存与冻结基线恢复

日志日期：2026-12-14 01:36:16 CST

## 目的

为论文中 15,000 与 75,000 测试窗口建立从原始值、索引到预测和权重的复算依据。

## 背景

HEAD 与论文提交 a9e8eefe3a2159b1b86adfe091e1eeeeed5be256 一致，已有未提交修改。已阅读 AGENTS、外部索引、HANDOFF 和 6 月抽样、P0、对比日志，核对磁盘完成状态。保持原分支、代码与历史结果。只处理两批 test。

## 操作

从仓库根执行，输出 D=/data2/syh/Time/run_outputs/2026-12-14_visual_router_v2_viera_error_diagnosis，P=/home/shiyuhong/application/miniconda3/envs/quito/bin/python。按项目并行处理，原始数据和 packed 读取以磁盘及 CPU 为主。启动采用 nohup setsid，命令主体如下。

```bash
bash "$D/scripts/run.sh" recover_cache
"$P" -B "$D/scripts/recover_raw.py"
"$P" -B "$D/scripts/recover_timefuse.py"
"$P" -B "$D/scripts/recover_timefuse.py" --medium
"$P" -B "$D/scripts/trace_timefuse_gate.py"
```

首次缓存启动未产生子进程状态，确认退出后重新启动并短间隔核查。最终各进程组依次为 625288、625890、624453、626019、626672，均正常完成。缓存读取的日志、状态、PID 位于 D/logs/recover_cache.*；原序列与基线各自的 main*.log、status*.json 与 pid* 位于 raw/ 和 timefuse/。复跑先在新的同级目录复制 scripts/ 并按脚本使用相对输出，避免混入旧产物。监控用 tail 和 cat 读取相应日志与状态，若需停正在运行的复跑任务，先用 ps -g 核实当次进程组，之后 kill -TERM -- -进程组号，不使用上述历史编号。

## 结果

两批共同 79 键，两张 SQLite 的共同记录一致。按行读取 2 个真值数组、640 个专家数组，五专家共享真值、行号未重复、形状为 48×1 且有限。独立重算 MAE/MSE 与索引的最大绝对差均为 5.6844e-14。对比两个版本的 Quito Parquet，并以数据加载器逐个复核。所有去重键的缓存真值与训练段统计量缩放后的未来完全相等，SNaive 与历史末 6 点重复 8 次完全相等。TimeFuse 两批测试权重和误差均已提取，17 维特征重算线性门控的 argmax 全部一致。

## 结论

已有结果足够逐点诊断，无需重训或重新提取视觉表征。旧 HANDOFF 的对比运行信息已由完成日志和实际文件更新。

## 下一步方案

复算并分别排序两种指标，区分真实未来极值、历史扰动导致的专家偏差及路由差异。
