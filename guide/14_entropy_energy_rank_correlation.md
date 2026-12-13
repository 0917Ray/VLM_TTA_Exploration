# 14. 多视图筛选准则的排序相关性与热力相关矩阵

固定 zero-shot CLIP 参数，对每张原图构造包含标准原图与随机增广视图的集合，在**可自由选择的筛选规则（`selection_criteria`，支持 `low_entropy`、`low_energy`、`high_delta_energy`、`low_delta_energy2`、`high_delta_energy2` 等）**之间两两比较视图偏好排序一致性，为每张原图、每对筛选准则计算带并列校正的 Kendall $\tau_b$ 与 Spearman $\rho$。最终汇总严格按 **数据集 → 模型 → 增广样本数（`views`）→ 随机种子（`seed`）** 排序，并输出**跨随机种子平均结果**、结构化 `.md` 总结报告以及 **Cross-module rounded-porcelain-tile correlation matrix** 风格的热力相关图。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`；下文命令默认在仓库根目录执行。

输出层级、`png/` 与 `pdf/` 分目录保存及逐任务即时落盘规则见 [统一输出目录规范](output_layout.md) 与 [逐任务输出与提前终止](output_layout.md#逐任务输出与提前终止)。

## 1. 环境、输入与入口检查

工作流入口：[评测配置](../configs/evaluation/14_entropy_energy_rank_correlation.yaml) → [评测脚本](../scripts/14_evaluate_entropy_energy_rank_correlation.py) → `runs/14_entropy_energy_rank_correlation/`；独立绘图与部分汇总入口：[单任务分布图配置](../configs/visualization/14_entropy_energy_rank_correlation.yaml)、[单任务分布图脚本](../scripts/14_plot_entropy_energy_rank_correlation.py)、[热力相关图配置](../configs/visualization/14_correlation_matrix.yaml)、[热力相关图脚本](../scripts/14_plot_correlation_matrix.py)、[基准准则专项对比图配置](../configs/visualization/14_reference_correlations.yaml)、[基准准则专项对比图脚本](../scripts/14_plot_reference_correlations.py)、[提前终止汇总脚本](../scripts/14_summarize_partial_rank_correlation.py)、[汇总柱状图配置](../configs/visualization/14_rank_correlation_summary.yaml) 与 [汇总柱状图脚本](../scripts/14_plot_rank_correlation_summary.py)。

```bash
python -m pip install --no-build-isolation -r requirements.txt
python -c "import sys, torch, scipy, clip, matplotlib; print(sys.executable); print(scipy.__version__); print(torch.cuda.device_count())"
python scripts/14_evaluate_entropy_energy_rank_correlation.py --help
```

## 2. 筛选规则与测量定义

### 2.1 可选筛选规则（`selection_criteria`）与多 `n` / 多 `mask_p` 独立准则展开

通过 YAML 的 `selection_criteria` / `n` / `mask_p` 或 CLI 的 `--selection-criteria` / `--n` / `--mask-p` 自由选择（按指定顺序决定矩阵行列与报告展示顺序）。其中：
- `high_delta_energy` / `low_delta_energy`（第一种能量差 $\Delta E_1$：Top-$n$ 相似度硬重置为 `0`）按 `n` 列表中的每个取值分别展开为独立的筛选准则 `high_delta_energy_n<k>` / `low_delta_energy_n<k>`；
- `low_delta_energy2` / `high_delta_energy2`（第二种能量差 $\Delta E_2$：Top-$p\%$ 视觉-语言逐元素乘积特征掩码）按 `mask_p` 列表中的每个保留比例 $p \in (0, 1]$ 分别展开为独立的筛选准则 `low_delta_energy2_p<slug>` / `high_delta_energy2_p<slug>`（例如 `mask_p: [0.1, 0.2]` 展开为 `low_delta_energy2_p0p1`、`low_delta_energy2_p0p2` 等；也支持直接在 `selection_criteria` 中显式写出参数化名称）：

| `selection_criteria` 名称 | 逐视图分数（FP64） | 偏好排序方向（Rank 1 = 最优先选中） | YAML 默认启用 |
| --- | --- | --- | :---: |
| `low_entropy` | $H_v = -\sum_{c=1}^K p_{vc}\ln p_{vc},\ p_v=\operatorname{softmax}(z_v)$ | 升序（低熵优先） | 是 |
| `low_energy` | $E_v = -\tau\log\sum_{c=1}^K \exp(z_{vc}/\tau)$ | 升序（低自由能优先） | 是 |
| `high_delta_energy`（按 `n` 展开为 `high_delta_energy_n<k>`） | $\Delta E_{1,v}(n) = E_{1,v}(n) - E_{0,v} = \frac{1}{n}\sum_{r=1}^n E_{r,v} - E_{0,v}$ | 降序（高边际能量间隔优先） | 是 |
| `low_delta_energy2`（按 `mask_p` 展开为 `low_delta_energy2_p<slug>`） | $\Delta E_{2,v}(p) = E_{2,v}(p) - E_{0,v}$（特征掩码前后能量差） | 升序（掩码后核心对齐保留最完整优先） | 是 |
| `high_delta_energy2`（按 `mask_p` 展开为 `high_delta_energy2_p<slug>`） | $\Delta E_{2,v}(p) = E_{2,v}(p) - E_{0,v}$ | 降序（高掩码能量变化量优先） | 是 |
| `high_entropy` | $H_v$ | 降序（高熵优先，反向诊断） | 否 |
| `high_energy` | $E_v$ | 降序（高自由能优先，反向诊断） | 否 |
| `low_delta_energy`（按 `n` 展开为 `low_delta_energy_n<k>`） | $\Delta E_{1,v}(n)$ | 升序（低 $\Delta E_1$ 优先，反向诊断） | 否 |

#### 第二种能量变化（$\Delta E_2$：视觉特征掩码能量差）五步定义

设第 $i$ 个视图的 $L_2$ 归一化图像特征为 $z_I(x_i)\in\mathbb{R}^D$，$K$ 个闭集类别的 $L_2$ 归一化文本特征为 $\{z_T(t_j)\}_{j=1}^K\in\mathbb{R}^{K\times D}$，CLIP 缩放系数为 $\alpha = \exp(\text{logit\_scale})$：
1. **原始相似度与定位 Top-1 文本特征**：计算 $s_j(x_i) = \alpha\big(z_I(x_i)\cdot z_T(t_j)\big)$，找出相似度最大的文本特征 $h_1(x_i) = z_T\big(t_{\arg\max_j s_j(x_i)}\big)$（并列按类别下标稳定打破）。
2. **Hadamard 乘积与 Top-$p\%$ 掩码生成**：计算逐元素乘积 $z_P(x_i) = z_I(x_i)\odot h_1(x_i)$，保留 $z_P(x_i)$ 中数值最大的前 $\max(1, \operatorname{round}(D\cdot p))$ 个维度为 `1`、其余置为 `0`，得到二值掩码 $m'(x_i)\in\{0,1\}^D$（默认 $p=10\%$，即 `mask_p: [0.1]`）。
3. **掩码后新相似度**：将掩码作用于图像特征并重新计算与全部 $K$ 类文本特征的缩放内积：
   $$s'_j(x_i) = \alpha\Big(\big(z_I(x_i)\odot m'(x_i)\big)\cdot z_T(t_j)\Big).$$
4. **掩码前后能量分数（FP64 `logsumexp`）**：
   $$E_0(x_i) = -\log\sum_{j=1}^K e^{s_j(x_i)/\tau},\qquad E_2(x_i;p) = -\log\sum_{j=1}^K e^{s'_j(x_i)/\tau}.$$
5. **求取第二种能量差**：$\Delta E_2(x_i;p) = E_2(x_i;p) - E_0(x_i)$。同一张图的多个 `mask_p` 共享单次 $z_P(x_i)$ 排序与同一次 CLIP 图像编码前向，无任何额外骨干网络开销。

其中：
- `tau`（默认 `1.0`）同时作用于 `low_energy` / `high_energy`、$\Delta E_{1,v}(n)$ 与 $\Delta E_{2,v}(p)$；`n` 支持整数或正整数列表（默认 `[1, 3, 5]`）；`mask_p` 支持 `(0, 1]` 内的单个比例或比例列表（默认 `[0.1]`），与 [实验 13](13_tpt_loss_functions.md) 的定义严格一致。
- `views` 定义每张图像的视图集合总大小（要求整数 $\ge 2$）：下标 `0` 固定为标准原图视图，其余 `views - 1` 个视图使用 RandomResizedCrop + RandomHorizontalFlip 随机增广；同一 `(dataset, model, views, seed)` 只执行一次 CLIP 前向，所有选定规则共享完全相同的视图特征与 logits。
- $\Delta E_1$ 与 $\Delta E_2$ 相对于 NeurIPS 2025 原论文（`arXiv:2510.11296`）及官方仓库的逐项公式对照见 [两种 $\Delta$Energy 定义审查](../idea/experiments_analysis/13_14_delta_energy_paper_vs_code_audit_20261212.md)。

### 2.2 成对秩相关与统计口径

- 对每个选定规则 $c$，按偏好方向计算平均名次 $r^{(c)} = \operatorname{rankdata}(u^{(c)}, \text{method='average'})$（`low_*` 取 $u^{(c)}=+s^{(c)}$，`high_*` 取 $u^{(c)}=-s^{(c)}$，均满足 Rank 1 = 最优先选中）。
- 对所有无序配对 $(c_a, c_b)$，在**同一视图成对的两个名次向量之间**计算 Kendall $\tau_b$（`variant='b'`）与 Spearman $\rho$，取值范围 $[-1, 1]$（`+1` 表示两规则选视图排序完全一致，`-1` 表示完全相反）。若某对中任一规则在单张图上的所有视图分数完全相同，该对记为 `null`（`undefined_reason: "constant_selection_scores"`）并排除出有效均值与标准差统计。
- 单任务（单 seed）内：`mean` 与 `std` 为跨有效原图的均值与**总体标准差（`ddof=0`）**。
- 跨随机种子平均：`mean_across_seeds` 为各 seed 均值的算术平均，`mean_seed_std` 为跨 seed **样本标准差（`ddof=1`；单 seed 时为 `null`）**。

## 3. 小规模验证（Smoke test）

```bash
python -m unittest discover -s tests -p 'test_14_*.py' -v
python scripts/14_evaluate_entropy_energy_rank_correlation.py \
  --config smoke_test/14_rank_correlation.yaml
```

单卡或 CPU 调试示例（可同时自定义筛选规则与 `n`）：

```bash
python scripts/14_evaluate_entropy_energy_rank_correlation.py \
  --config smoke_test/14_rank_correlation.yaml \
  --devices cuda:0 --num-workers 0 \
  --selection-criteria low_entropy low_energy high_delta_energy --n 1 3 5
```

## 4. 正式运行与自定义筛选规则

当前检入的 `configs/evaluation/14_entropy_energy_rank_correlation.yaml` 启用 4 数据集 × 2 模型（`RN50`, `ViT-B/16`）× `views: [128]`（`16, 32, 64` 可按需解注）× `seeds: [123]`（`42, 66` 可按需解注）× 5 类基础筛选规则（`low_entropy`、`low_energy`、`high_delta_energy` 配 `n: [1, 3, 5]`，以及 `low_delta_energy2`、`high_delta_energy2` 配 `mask_p: [0.1, 0.2, 0.3]`，共展开为 **11 项独立筛选准则**与 $11 \times 11$ 热力相关矩阵；若配置中固定 `run_name` 的同名目录已存在，重跑时附加 `--run-name <新名称>`）：

```bash
python scripts/14_evaluate_entropy_energy_rank_correlation.py \
  --config configs/evaluation/14_entropy_energy_rank_correlation.yaml
```

CLI 覆盖示例（自定义筛选规则子集、多 `n` 或反向诊断规则）：

```bash
# 只对比 low_entropy 与多个 n 的 high_delta_energy（展开为 4 项准则：low_entropy + n=1,3,5）
python scripts/14_evaluate_entropy_energy_rank_correlation.py \
  --config configs/evaluation/14_entropy_energy_rank_correlation.yaml \
  --selection-criteria low_entropy high_delta_energy --n 1 3 5 \
  --run-name entropy_vs_delta_e_multi_n

# 对比 low_entropy、high_delta_energy 与多种掩码比例 p 的 delta_energy2（p=5%, 10%, 20%）
python scripts/14_evaluate_entropy_energy_rank_correlation.py \
  --config configs/evaluation/14_entropy_energy_rank_correlation.yaml \
  --selection-criteria low_entropy high_delta_energy low_delta_energy2 high_delta_energy2 \
  --n 1 3 --mask-p 0.05 0.1 0.2 \
  --run-name delta_e1_vs_delta_e2_multi_p
```

## 5. 输出结构、总结顺序与热力相关图

输出目录与汇总表严格按 **数据集（`dataset`）→ 模型（`model`）→ 增广样本数（`views`）→ 随机种子（`seed`）** 组织，并在组合级与运行级提供跨随机种子平均结果及圆角瓷砖热力相关图：

```text
runs/14_entropy_energy_rank_correlation/idea_rank_correlation/run_<id>/
├── metadata/
│   ├── resolved_config.yaml                  # 生效参数（含 selection_criteria, reference_criteria, n, mask_p, tau）、公式定义与 SHA256
│   ├── plot_config.yaml                      # 分布直方图配置快照
│   ├── matrix_plot_config.yaml               # 热力相关图配置快照
│   ├── reference_plot_config.yaml            # 基准准则专项对比图配置快照
│   ├── task_plan.json / task_results.json / RUN_STATUS.json / COMPLETED.json
├── <dataset>/<model_slug>/views_<V>/
│   ├── seed_<seed>/
│   │   ├── metadata/ (task_config.json, task_result.json, COMPUTE_COMPLETED/PLOTS_COMPLETED/COMPLETED.json)
│   │   ├── logs/worker.log
│   │   ├── predictions/view_metrics.jsonl
│   │   ├── metrics/
│   │   │   ├── sample_scores.{json,csv,md}   # 每张原图 × 每对筛选规则的相关系数
│   │   │   ├── results.{json,csv,md}         # 该 seed 的两两配对统计
│   │   │   └── matrix.{json,csv,md}          # 该 seed 的完整 M×M 相关矩阵
│   │   └── plots/
│   │       ├── distributions/                # 逐对分布直方图独立重绘包（png/ + pdf/）
│   │       └── correlation_matrix/           # 该 seed 的圆角瓷砖热力相关图独立重绘包（png/ + pdf/）
│   └── summary/
│       ├── metrics/
│       │   ├── results.{json,csv,md}         # 该 (dataset, model, views) 逐 seed 结果
│       │   ├── average_results.{json,csv,md} # 该组合跨随机种子平均结果
│       │   ├── average_matrix.{json,csv,md}  # 该组合跨随机种子平均 M×M 相关矩阵
│       │   └── vs_{low_entropy,low_energy}_{results,average_results}.{json,csv,md} # 基准准则专项表
│       ├── reports/
│       │   ├── summary.md                    # 该组合分层可读总结（含 Low Entropy / Low Energy 专项对比与平均矩阵）
│       │   └── reference_correlations.md     # 该组合 Low Entropy / Low Energy 专项报告
│       └── plots/
│           ├── correlation_matrix/           # 该组合跨 seed 平均圆角瓷砖热力相关图（png/ + pdf/）
│           └── reference_correlations/       # 该组合 Low Entropy / Low Energy 柱状对比图（png/ + pdf/）
└── summary/
    ├── metadata/COMPLETED.json
    ├── metrics/
    │   ├── results.{json,csv,md}             # 全局逐 seed 表（严格按 dataset -> model -> views -> seed 排序）
    │   ├── average_results.{json,csv,md}     # 全局跨 seed 平均表（严格按 dataset -> model -> views 排序）
    │   ├── matrix_results.{json,csv,md}      # 全局逐 seed 完整 M×M 矩阵数据
    │   ├── average_matrix_results.{json,csv,md} # 全局跨 seed 平均 M×M 矩阵数据
    │   └── vs_{low_entropy,low_energy}_{results,average_results}.{json,csv,md} # 基准准则专项表
    ├── reports/
    │   ├── summary.md                        # 全局分层 .md 总结报告（含 Low Entropy / Low Energy 专项对比节）
    │   └── reference_correlations.md         # 全局独立专项报告：Low Entropy / Low Energy 与其余全部准则相关性
    └── plots/
        ├── correlation_matrix/               # 全局跨 seed 平均圆角瓷砖热力相关图 + 总览面板图（png/ + pdf/）
        └── reference_correlations/           # 专项对比总览圆角瓷砖热力图 + 按数据集×模型分组柱状对比图（png/ + pdf/）
```

热力相关图采用统一 Luojia × CityU **Cross-module rounded-porcelain-tile correlation matrix** 样式（`scripts/publication_style.py` + `configs/visualization/14_correlation_matrix.yaml`）：
- 双极瓷釉色带：`#004E51 → #9BBEC0 → #FFFFFF → #CC95A1 → #971B49`（范围 `[-1, +1]`，白底混色 `tile_glaze = 0.54`），每个单元格绘制圆角瓷砖（`tile_size = 0.82`、`tile_rounding = 0.12`、`tile_edge_width = 1.60`、`edgecolor = #1E272B`）与深色粗体数值（含跨 seed 或图间 `±SD` 标注），四侧 2.5 pt 矿物墨色边框与等高色条，同时导出 300 DPI PNG 与透明矢量 PDF。

## 6. 无需模型的独立重绘

1. **原位或跨目录重绘任意热力相关图包**（如 `summary/plots/correlation_matrix` 或单任务 `seed_<seed>/plots/correlation_matrix`）：
   ```bash
   python "$RUN_DIR/summary/plots/correlation_matrix/plot_correlation_matrix.py" \
     --bundle "$RUN_DIR/summary/plots/correlation_matrix"
   ```
2. **原位或批量重绘单任务分布直方图包**：
   ```bash
   python scripts/14_plot_entropy_energy_rank_correlation.py \
     --run-dir "$RUN_DIR" \
     --config configs/visualization/14_entropy_energy_rank_correlation.yaml
   ```
3. **对已完成运行无推理补齐/刷新汇总与基准准则专项图表**（不改动任务原始预测与完成标记）：
   ```bash
   python scripts/14_evaluate_entropy_energy_rank_correlation.py \
     --refresh-summaries "$RUN_DIR"
   ```
4. **原位或跨目录重绘基准准则专项图包**（`Low Entropy` / `Low Energy` 专项热力图与分组柱状图）：
   ```bash
   python "$RUN_DIR/summary/plots/reference_correlations/plot_reference_correlations.py" \
     --bundle "$RUN_DIR/summary/plots/reference_correlations"
   ```

## 7. 提前终止汇总

当大规模运行中途停止时，使用 `scripts/14_summarize_partial_rank_correlation.py` 仅采纳已具备 `COMPLETED.json` 的任务，按 `dataset -> model -> views -> seed` 顺序生成分层 `.md` 报告、跨随机种子平均表与圆角瓷砖热力相关图：

```bash
python scripts/14_summarize_partial_rank_correlation.py --run-dir "$RUN_DIR"
```
