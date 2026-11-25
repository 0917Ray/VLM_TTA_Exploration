# Smoke test

专用验证脚本、子进程 fixture 和专用配置放在本目录。小规模评测复用 `scripts/` 中的正式入口及配置，通过 CLI 限制样本和参数；结果统一写入 `smoke_test/outputs/<工作流>/`，由 `.gitignore` 排除。

| 工作流 | 输出根目录（均位于 `smoke_test/outputs/`） | 命令与检查项 |
| --- | --- | --- |
| CLIP zero-shot | `1_clip_zero_shot/` | [Guide 1](../guide/1_clip_zero_test.md#3-小规模验证smoke-test) |
| 标准 TPT | `2_tpt_classification/` | [Guide 2](../guide/2_tpt_classification.md#3-小规模验证smoke-test) |
| 低熵视图筛选 | `3_tpt_selection_fraction_ablation/` | [Guide 3](../guide/3_tpt_selection_fraction_ablation.md#3-小规模验证smoke-test) |
| LR 消融 | `4_tpt_lr_ablation/` | [Guide 4](../guide/4_tpt_lr_ablation.md#2-小规模验证smoke-test) |
| LR × Steps | `5_tpt_lr_steps_ablation/` | [Guide 5](../guide/5_tpt_lr_steps_ablation.md#2-小规模验证smoke-test) |
| Data-wise LR | `6_datawise_lr_tpt/` | [Guide 6](../guide/6_datawise_lr_tpt.md#3-小规模验证smoke-test) |
| 状态转移 | `7_tpt_transition_stats/` | [Guide 7](../guide/7_tpt_transition_stats.md#3-小规模验证smoke-test) |
| 梯度对齐 | `8_tpt_gradient_alignment/` | [Guide 8](../guide/8_tpt_gradient_alignment.md#4-小规模验证smoke-test) |
| CPU 后处理 | `8_postprocess/<timestamp>/` | `python smoke_test/8_postprocess_smoke.py` |
| 子进程生命周期单元测试 | `test_8_lifecycle/`、`test_9_lifecycle/`（测试后自动清理） | `tests/test_8_tpt_gradient_alignment.py`、`tests/test_9ce_probe_tta.py` |
| CE Probe TTA | `9ce_probe_tta/` | [Guide 9](../guide/9ce_probe_tta.md#3-配置检查与小规模验证smoke-test) |
| TPT Prompt SVD | `10_tpt_prompt_svd/` | [Guide 10](../guide/10_tpt_prompt_svd.md#3-小规模验证smoke-test) |
| TPT Prompt 矩阵保存 | `11_tpt_prompt_matrix/` | [Guide 11](../guide/11_tpt_prompt_matrix.md#3-小规模验证) |

命令从仓库根目录执行。输出根目录下可能继续追加 `idea_<name>/`、`run_<id>/`，以各 guide 为准。模拟数据与少量真实样本仅用于验证流程；正式实验输出使用 `runs/`。单元测试源文件放在 `tests/`，所需子进程 fixture 放在本目录。
