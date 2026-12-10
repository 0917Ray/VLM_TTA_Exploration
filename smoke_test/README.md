# Smoke test 索引

本目录存放各工作流的小规模验证专用配置、辅助脚本与子进程测试 fixture（纳入 Git 版本管理）。小规模验证默认复用 `scripts/` 中的正式评测入口，通过 CLI 或本目录专用 YAML 限制样本数与计算规模；所有运行生成的日志、统计表与图表统一输出至 `smoke_test/outputs/<workflow>/[idea_<name>/]run_<id>/`（已由 `.gitignore` 排除，不与正式 `runs/` 混合汇总）。

**评测与输出约定**：TPT 更新使用增广及筛选视图，最终评测的 loss、预测概率与分类指标一律使用标准原图视图 `views[:1]`（回归用例见 `tests/test_original_view_evaluation.py`）。产物分层、状态标记（`metadata/COMPLETED.json`）及图片 `png/`、`pdf/` 分目录保存遵循 [统一输出目录规范](../guide/output_layout.md)。

以下命令均在**仓库根目录**、`clip` Conda 环境中执行；少量样本指标仅用于验证执行链路与输出结构。

| 工作流 | 输出根目录（位于 `smoke_test/outputs/` 下） | 命令与判据 |
| --- | --- | --- |
| 0 数据集可视化 | `0_dataset_visualizations/` | [Guide 0](../guide/0_preparation.md#4-小规模验证smoke-test) |
| 1 CLIP zero-shot | `1_clip_zero_shot/` | [Guide 1](../guide/1_clip_zero_test.md#3-小规模验证smoke-test) |
| 2 标准 TPT | `2_tpt_classification/` | [Guide 2](../guide/2_tpt_classification.md#3-小规模验证smoke-test) |
| 3 TPT 超参数消融（筛选 / 提示词 / LR / 步数） | `3_tpt_ablations/` | [Guide 3](../guide/3_tpt_ablations.md#3-小规模验证smoke-test) |
| 4 Data-wise LR TPT | `4_datawise_lr_tpt/` | [Guide 4](../guide/4_datawise_lr_tpt.md#3-小规模验证smoke-test) |
| 5 TPT 状态转移统计 | `5_tpt_transition_stats/` | [Guide 5](../guide/5_tpt_transition_stats.md#4-小规模验证smoke-test) |
| 6 TPT 梯度对齐 | `6_tpt_gradient_alignment/` | [Guide 6](../guide/6_tpt_gradient_alignment.md#4-小规模验证smoke-test) |
| 6 CPU 后处理专项 | `6_postprocess/run_<timestamp>/` | `python smoke_test/6_postprocess_smoke.py` |
| 7 CE Probe TTA | `7_ce_probe_tta/` | [Guide 7](../guide/7_ce_probe_tta.md#3-小规模验证smoke-test) |
| 8 TPT Prompt SVD | `8_tpt_prompt_svd/` | [Guide 8](../guide/8_tpt_prompt_svd.md#3-小规模验证smoke-test) |
| 9 TPT Prompt 矩阵保存 | `9_tpt_prompt_matrix/` | [Guide 9](../guide/9_tpt_prompt_matrix.md#3-小规模验证smoke-test) |
| 10 EM / CE 方向曲率 | `10_tpt_directional_curvature/` | [Guide 10](../guide/10_tpt_directional_curvature.md#3-小规模验证smoke-test) |
| 11 同一 EM 方向交叉目标 | `11_tpt_em_path/` | [Guide 11](../guide/11_tpt_em_path.md#3-小规模验证smoke-test) |
| 12 Delta Energy / Entropy | `12_delta_energy_and_entropy/` | [Guide 12](../guide/12_delta_energy_and_entropy.md#4-小规模验证smoke-test) |
| 13 TPT Loss Function 对比 | `13_tpt_loss_functions/` | [Guide 13](../guide/13_tpt_loss_functions.md#5-小规模验证smoke-test) |
| 14 Entropy / Energy 排序相关性 | `14_entropy_energy_rank_correlation/` | [Guide 14](../guide/14_entropy_energy_rank_correlation.md#3-小规模验证smoke-test)（专用配置 `smoke_test/14_rank_correlation.yaml`） |
| 15 Energy / Entropy 分箱准确率 | `15_energy_entropy_accuracy/` | [Guide 15](../guide/15_energy_entropy_accuracy.md#3-小规模验证smoke-test)（专用配置 `smoke_test/15_energy_entropy_accuracy.yaml`） |
| 子进程生命周期单元测试 | `test_6_lifecycle/`、`test_7_lifecycle/`（自动清理） | `python -m unittest tests/test_6_tpt_gradient_alignment.py tests/test_7_ce_probe_tta.py` |
