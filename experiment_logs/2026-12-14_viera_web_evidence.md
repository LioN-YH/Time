# ViERA 论文关键数据与分析的仓库整理和复核

日志日期：2026-12-14 14:25:58 CST

## 目的

使网页版 GPT 可以从 GitHub 直接读取并独立复算论文第四章的关键误差证据，避免依赖服务器路径、压缩包或大模型文件。

## 背景

论文实验基准为 a9e8eefe3a2159b1b86adfe091e1eeeeed5be256。目标为 LioN-YH/Time 的 exp/visual-router-v2-round2-exploration 分支。整理前已核实该分支的远端提交与本地 HEAD 一致。工作树原有其他日期的训练入口和文档修改，须单独保留。

## 操作

在 experiment_summaries/visual_router_v2_round2/viera_error_analysis/ 建立入口，使用 /home/shiyuhong/application/miniconda3/envs/quito/bin/python -B 执行 scripts/export_tables.py，从同日原诊断和小节目录读取、按批次及 ViERA 三种子 MSE 排名分片。交叉核查原数据卡、统计与分组口径，附出处与许可。将原始报告和小节适配为仓库相对链接。使用 scripts/verify.py 核对两批指标、方法间净差额与链接，在独立目录运行 scripts/figures.py 重绘并按字节比较。最初覆盖次数以 1.0 的形式保存，验证脚本改为按数值读取，保留原表。使用本地 Git 只选择与本次诊断相关的变更，推送前后分别用 git ls-remote 核实目标分支。

## 结果

两批分别为 15,000 和 75,000 窗，划为 36 个每个 2,500 行的 CSV。79 个交集键、两批均值和分位数、7 个案例的各专家与路由误差、6 个目标点的覆盖统计均核对通过。3 张论文图用仓库表独立生成后与原 PNG 完全相同。大规模前三窗贡献 ViERA 自身 97.75% 的平方误差；TimeFuse 最大两窗贡献两者净差额的 99.22%。未复制完整原始 Parquet、视觉特征、模型参数或全量预测缓存。

## 结论

仓库内可直接检查论文关键表格与误差分布，原始训练和全部冻结模型前向的复核仍需原服务器。该资料不改变正式实验结果。

## 下一步方案

引用时锁定实验分支或推送后的提交，先读 README.md 和 report.md，再核对对应 CSV。图表编号与论文正文合并时统一。
