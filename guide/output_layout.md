# 统一输出目录规范

所有实验采用统一的“**实验身份 → 产物用途**”分层结构：先按运行（`run_<id>/`）、参数组合与随机种子（`seed_<seed>/`）隔离身份，再按用途归入 `metadata/`、`logs/`、`metrics/`、`predictions/`、`checkpoints/`、`reports/`、`plots/`，**只创建实际有内容的目录**。正式实验写入 `runs/<workflow>/`，流程验证写入 `smoke_test/outputs/<workflow>/`，两套输出严格隔离、不混合汇总。

```text
<workflow>/[idea_<variant>/]run_<id>/
├── metadata/                 # resolved_config.yaml、任务清单、运行级 COMPLETED.json / FAILED.json
├── logs/                     # 运行级调度日志
├── <combination>/            # 模型、数据集、LR、筛选设置、loss 等参数组合
│   ├── metadata/combination.json
│   ├── seed_<seed>/
│   │   ├── metadata/         # task_config、task_result、COMPUTE_COMPLETED / PLOTS_COMPLETED / COMPLETED.json
│   │   ├── logs/             # worker.log、task.log、plots.log / postprocess.log
│   │   ├── metrics/          # results.{json,csv,md} 等统计表
│   │   ├── predictions/      # 逐样本测量、预测、保留的 prompt 矩阵/谱/特征
│   │   └── plots/            # 该任务的完整独立重绘包 + png/、pdf/
│   └── summary/metrics/      # 当前参数组合内的跨 seed 汇总表
└── summary/
    ├── metrics/              # 保留组合身份的运行级汇总与对比表
    ├── reports/              # 汇总索引、可读报告与结论说明
    ├── plots/                # 运行级跨组合/跨 seed 图表与重绘包
    ├── by_seed/seed_<seed>/  # 按需固定单个 seed 比较不同参数组合
    └── by_dataset/<dataset>/ # 按需固定单个数据集汇总对比
```

**核心存储边界**：

- **预训练输入 vs 运行生成状态**：预训练 CLIP 权重固定读取根目录 `models/`；运行期生成的共享状态（如实验 7 `shared_probes/<probe组合>/seed_<seed>/checkpoints/probe_state.pt`）保存在所属层级的 `checkpoints/`。
- **研究证据归入 `predictions/`**：逐样本测量、保存的 prompt token 矩阵与奇异值谱均属正式研究产物，保存在 `predictions/` 而非临时缓存。
- **同源多格式导出**：`metrics/` 内同一份统计表的 JSON、CSV、Markdown 由同一批记录直接导出；JSON/CSV 保留完整浮点精度，单 seed 的不可估标准差保留原定义（如 `null` 或 `0`），组合级与运行级汇总绝不把不同模型、数据集或超参数直接混算平均。
- **原图评测准则**：TPT 更新步骤使用增广及低熵筛选视图；最终评测的 loss、预测概率和分类准确率一律使用标准 CLIP 中心裁剪原图 `views[:1]`（$p_0=\mathrm{softmax}(z(x_0;\theta))$）。
- **每次执行独立目录**：新启动的实验默认生成唯一 `run_<id>/`（部分配置显式指定固定 `run_name` 时遇到同名目录会拒绝覆盖，重跑需传 `--run-name <新名称>` 或改为 `null`）；早期缺少运行层的历史结果统一归档在 `run_legacy/`。

## 逐任务输出与提前终止

单次运行包含多个子任务时，每个任务完成自身计算后立即落盘数据、统计表与任务图表（若启用绘图），随后写入任务完成标记，不等待其他数据集、模型或 seed 结束。

| 工作流 | 逐任务输出位置（相对 `run_<id>/`） | 输出时机 |
| --- | --- | --- |
| 0 数据可视化 | `<dataset>/plots/` | 每个数据集画廊生成后立即保存 PNG/PDF |
| 1 Zero-shot | `<dataset>/<all\|correct\|incorrect>/<model>/` | 每个分组任务结束即写表并出图，持续刷新 `summary/` |
| 2 标准 TPT、3 TPT 超参数消融 | `task_<model>__<dataset>__<参数摘要>/seed_<seed>/` | worker 返回前保存独立指标、图表（启用时）及完成状态 |
| 4 Data-wise LR、5 状态转移 | `<combination>/seed_<seed>/` | worker 返回前保存逐样本记录、统计表、图表与重绘包 |
| 6 梯度对齐 | `<combination>/seed_<seed>/` | GPU 计算完成即落盘并送入 CPU 后处理队列独立出图 |
| 7 CE Probe TTA | `<combination>__method_<method>/seed_<seed>/` | 每个方法任务完成即出表与图；单数据集跑完后另存跨方法汇总 |
| 8 Prompt SVD、9 Prompt 矩阵 | `<model>__<dataset>/seed_<seed>/` | worker 返回前保存谱/矩阵、准确率及允许的图表 |
| 10 方向曲率、11 EM 路径 | `<combination>/seed_<seed>/` | 每个任务计算完成后立即启动其独立绘图进程 |
| 12 Energy/Entropy、13 Loss 对比 | `<dataset>/n_<n>/[<model>__lr_<lr>/][<loss组合>/]seed_<seed>/` | 逐任务先保存逐样本测量与准确率，再生成图表；全部结束后生成总汇总 |
| 14 排序相关性 | `<dataset>/<model>/views_<V>/seed_<seed>/` | 每个任务完成后立即写出逐样本相关性、统计表、分布图与圆角瓷砖热力相关图 |
| 15 Energy/Entropy 分箱准确率 | `<dataset>/<model>/bin_<bin>/seed_<seed>/` | 每个任务完成后立即写出逐样本测量、区间表与 9 张分箱柱图 |

**状态标记与中断恢复约定**：

- **任务级标记**：使用 `task_outputs.py` 的工作流（1、2–5、7–9、12–15）按顺序在任务 `metadata/` 写入 `COMPUTE_COMPLETED.json`（计算已落盘）→ `PLOTS_COMPLETED.json`（绘图成功）→ `COMPLETED.json`（该任务全部输出步骤完成）；实验 10/11 分别检查任务 `metadata/COMPLETED.json`（计算）与 `metadata/PLOTS_COMPLETED.json`（绘图）；实验 6 需等待 CPU 后处理写出任务 `metadata/COMPLETED.json`。
- **绘图失败保留计算结果**：若仅绘图报错，已有测量与统计表完整保留，并在 `metadata/` 记录 `PLOTS_FAILED.json`（或 `PLOT_FAILED.json` / `POSTPROCESS_FAILED.json`），直接调用对应实验指南的独立重绘命令即可补齐图表。
- **提前终止读取规则**：运行中途终止时，仅带有任务级完成标记的子目录代表完整样本集合；部分工作流输出的 `partial_summary/` 仅聚合已完成任务，未完成任务的 JSONL/矩阵不可当作全量样本使用。**整次运行根目录的 `metadata/COMPLETED.json` 仅在所有必需计算与后处理全部成功后生成**。

## 完整独立重绘包

```text
plots/
├── <图表数据>.csv            # 完整精度绘图数据（部分实验另含 JSON/JSONL 或 manifest）
├── <绘图配置>.yaml/.json     # 本次生效的完整样式与数据相对路径配置
├── <独立绘图脚本>.py         # 内嵌路径辅助函数、配合同目录 publication_style.py 可脱离仓库运行的脚本快照
├── publication_style.py
├── png/<图名>.png
└── pdf/<图名>.pdf
```

所有图片统一按最末级图片目录下的 `png/` 与 `pdf/` 存放，同名 PNG 与 PDF 主体一致；数据、配置、manifest（若有）与独立脚本共享在 `png/`、`pdf/` 之外的 `plots/` 根目录。统一视觉规范与全量图包刷新工具见 [统一绘图样式与全量重绘](plotting_style.md)。

## 历史目录迁移维护

仓库提供幂等迁移工具，用于核验或整理旧版平铺输出（所有命令在仓库根目录、`clip` 环境下执行，迁移前须确认无正在写入同目录的进程）：

```bash
conda activate clip
# 1. 仅生成迁移计划并核对冲突（不移动文件）
python scripts/migrate_output_layout.py --report /tmp/tta_output_layout_plan.json

# 2. 确认无冲突后执行字节级 SHA-256 校验迁移
python scripts/migrate_output_layout.py --apply --report /tmp/tta_output_layout_apply.json
```

再次运行计划模式应显示 `moved: 0` 与 `reference_files_updated: 0`。若需整理旧版未分 `png/`、`pdf/` 子目录的图片，可运行 `python scripts/migrate_figure_formats.py --report smoke_test/outputs/figure_format_migration/migration_report.json`。
