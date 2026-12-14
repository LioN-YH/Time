# ViERA 第四章误差分布小节与排版验收

日志日期：2026-12-14 12:50:27 CST

## 目的

将本次诊断整理成可编辑、可直接用于论文讨论的小节，清楚区分正式指标与事后敏感性分析。

## 背景

两批误差差异与两种方法的性能差额由不同窗口主导。论文需要同时讨论这两个问题和反例。未取得学位论文模板，采用独立编号和通用 A4 版式。

## 操作

在 /data2/syh/Time/run_outputs/2026-12-14_visual_router_v2_viera_thesis_section/ 中编写 ViERA_section.md，使用 /home/shiyuhong/application/miniconda3/envs/quito/bin/python -B scripts/publish.py 生成 Word 与 PDF，排版通过本机 LibreOffice 转换。逐页预览并修正图题与正文的解析和间距，使用同一环境运行 scripts/check.py，比对三张表的数值、ZIP 和原生 Word 表格、图片、PDF 每页标题与图表。最后打包并从临时解压目录独立验证。

## 结果

ViERA_section.docx、ViERA_section.pdf、ViERA_section.md 与 ViERA_section_bundle.zip 均已生成，三页包含三张表与三幅双联图。包内图源和脚本可直接重绘。报告以 75k 的 MSE 前三窗解释分布，以相同时刻低值刻画尺度效应，再以两种路由实例和相同掩码表解释方法间差额。三表检查、原生资源、分页与独立解压核验通过。

## 结论

两批的典型误差接近。75k 内 67.85% 的 MSE 改善几乎全部由两窗贡献，在排除相关通道后 MSE 排名反转，平均 MAE 优势仍在。未改动正式实验、旧诊断或模型。

## 下一步方案

论文合并时按全文编号调整图表，并保留样本筛选与训练段标准化的说明。
