# VLM CLIP Adaptation Experiments

本仓库以 OpenAI CLIP（`RN50` 与 `ViT-B/16`）为基础，在四个 ImageNet 分布偏移变体上评测 Zero-shot 与 Test-Time Prompt Tuning（TPT），提供从环境准备、数据检查、多卡并行评测、统计汇总到独立可复现科研绘图的完整工作流（`0`–`15`），涵盖视图筛选准则、提示词初始化、学习率与步数消融、逐样本学习率选择、状态转移、梯度对齐、CE Probe 子空间引导、Prompt 矩阵谱与几何结构、方向曲率、优化路径、Energy / $\Delta$Energy₁（Top-$n$ 置零）/ $\Delta$Energy₂（Top-$p\%$ 特征掩码）/ Entropy 演化与损失函数对比、多视图筛选准则排序相关性矩阵及分箱准确率分析。

## 核心协议与输出规范

- **原图评测准则**：TPT 更新阶段使用增广视图及指定筛选准则；最终评测的 loss、预测概率、预测类别与准确率一律在标准 CLIP 中心裁剪原图 `views[:1]` 上计算（$p_0=\mathrm{softmax}(z(x_0;\theta))$）。
- **共享类别与参数约定**：
  - 文本类别名称统一来自 [imagenet_classes_tpt.json](configs/evaluation/imagenet_classes_tpt.json)，类别索引对照来自 [imagenet_class_index.json](configs/visualization/imagenet_class_index.json)。
  - ImageNet-A 与 ImageNet-R 仅在各自 200 个有效候选类别中预测；ImageNet-V2 与 ImageNet-Sketch 使用全部 1,000 类。
  - Episodic TPT 仅更新可学习 prompt context token（`prompt_learner.ctx`），冻结图像与文本编码器，每张测试图像适应完成后立即重置参数与优化器状态。
- **统一输出与独立重绘包**：所有运行按 `runs/<workflow>/[idea_<name>/]run_<id>/` 隔离，内部按参数组合、随机种子与产物用途（`metadata/`、`logs/`、`metrics/`、`predictions/`、`checkpoints/`、`reports/`、`plots/`）组织；所有图表按最末级 `plots/png/`（300 DPI）与 `plots/pdf/`（透明矢量）保存，并在格式目录外保留完整精度数据、配置与独立重绘脚本。详见 [统一输出目录规范](guide/output_layout.md) 与 [统一绘图样式与全量重绘](guide/plotting_style.md)。

## 快速开始

克隆仓库并进入项目根目录（下文命令均从仓库根目录执行）：

```bash
git clone https://github.com/0917Ray/VLM_TTA_Exploration.git
cd VLM_TTA_Exploration
```

### 1. 安装环境

```bash
conda create -n clip python=3.10 -y
conda activate clip
python -m pip install --upgrade pip
```

按机器 CUDA 版本安装 PyTorch（以 CUDA 13.0 为例；其他环境请参考 [PyTorch 官方选择器](https://pytorch.org/get-started/locally/)）：

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu130
python -m pip install 'setuptools<81'
python -m pip install --no-build-isolation -r requirements.txt
python scripts/1_evaluate_clip_zeroshot.py --help
```

完整环境检查说明见 [准备工作](guide/0_preparation.md)。

### 2. 准备数据集与本地权重

四个评测数据集规格如下（下载、解压与校验步骤见 [数据集准备](guide/0_preparation.md#2-数据集准备)）：

| 数据集 | 简介 | 类别数 | 图像数 | 解压后大小 |
| --- | --- | ---: | ---: | ---: |
| ImageNet-V2（MatchedFrequency） | 重新采集的 ImageNet 测试集 | 1,000 | 10,000 | 约 1.24 GB |
| ImageNet-A | 易使 ImageNet 分类器误判的自然图像 | 200 | 7,500 | 约 0.68 GB |
| ImageNet-R | 艺术创作、卡通等非照片风格图像 | 200 | 30,000 | 约 2.17 GB |
| ImageNet-Sketch | 对应 ImageNet 类别的素描图像 | 1,000 | 50,889 | 约 8.17 GB |

数据集根目录须直接包含类别子目录：

```text
data/raw/imagenetv2/<0-999>/...
data/raw/imagenet-a/<wnid>/...
data/raw/imagenet-r/<wnid>/...
data/raw/imagenet-sketch/<wnid>/...
```

下载本地 CLIP 权重（离线评测直接读取 `models/`）：

```bash
mkdir -p models
python - <<'PY'
import clip

for name in ("RN50", "ViT-B/16"):
    clip.load(name, device="cpu", download_root="models")
PY
```

| 模型 | 图像编码器 | 本地权重 | 文件大小 |
| --- | --- | --- | ---: |
| CLIP RN50 | ResNet-50 | `models/RN50.pt` | 约 255.83 MB |
| CLIP ViT-B/16 | ViT-Base，16 × 16 patch | `models/ViT-B-16.pt` | 约 350.84 MB |

可选生成四个数据集随机 10 个类别的标注拼图至 `runs/0_dataset_visualizations/run_<id>/`：

```bash
python scripts/0_visualize_datasets.py --config configs/visualization/0_datasets.yaml
```

### 3. 运行 Smoke Test 与单元测试

单卡小样本快速验证标准 TPT 全链路（产物写入 `.gitignore` 忽略的 `smoke_test/outputs/`）：

```bash
python scripts/2_evaluate_tpt.py \
  --config configs/evaluation/2_tpt_classification.yaml \
  --models ViT-B/16 --datasets imagenet-a \
  --devices cuda:0 --seeds 42 --num-workers 0 \
  --views 8 --selection-fraction 0.25 --limit 8 \
  --output-root smoke_test/outputs/2_tpt_classification --idea smoke
```

运行单元测试（以实验 14 为例）：

```bash
python -m unittest discover -s tests -p 'test_14_*.py' -v
```

全部工作流的快速验证入口见 [Smoke test 索引](smoke_test/README.md)。

## 实验工作流总览（`0`–`15`）

各实验的实际模型、数据集、设备数、seeds 与 `run_name` 以对应 YAML 及运行生成的 `metadata/resolved_config.yaml` 为准；输出统一写入 `<输出根目录>/[idea_<name>/]run_<id>/`（不纳入版本控制）：

| 编号与工作流 | 评测配置 | 执行入口 | 输出根目录 | 详细指南 |
| --- | --- | --- | --- | --- |
| 0 数据集可视化 | `configs/visualization/0_datasets.yaml` | `scripts/0_visualize_datasets.py` | `runs/0_dataset_visualizations/` | [Guide 0](guide/0_preparation.md) |
| 1 Pure CLIP Zero-shot | `configs/evaluation/1_clip_zero_shot.yaml` | `scripts/1_evaluate_clip_zeroshot.py`（或 `clip-evaluate`） | `runs/1_clip_zero_shot/` | [Guide 1](guide/1_clip_zero_test.md) |
| 2 标准 TPT | `configs/evaluation/2_tpt_classification.yaml` | `scripts/2_evaluate_tpt.py` | `runs/2_tpt_classification/` | [Guide 2](guide/2_tpt_classification.md) |
| 3 TPT 超参数消融 | `configs/evaluation/3_tpt_ablations.yaml` | `scripts/3_evaluate_tpt_ablations.py` | `runs/3_tpt_ablations/` | [Guide 3](guide/3_tpt_ablations.md) |
| 4 Data-wise LR TPT | `configs/evaluation/4_datawise_lr_tpt.yaml` | `scripts/4_evaluate_datawise_lr_tpt.py` | `runs/4_datawise_lr_tpt/` | [Guide 4](guide/4_datawise_lr_tpt.md) |
| 5 TPT 状态转移统计 | `configs/evaluation/5_tpt_transition_stats.yaml` | `scripts/5_evaluate_tpt_transition_stats.py` | `runs/5_tpt_transition_stats/` | [Guide 5](guide/5_tpt_transition_stats.md) |
| 6 TPT 梯度对齐 | `configs/evaluation/6_tpt_gradient_alignment.yaml` | `scripts/6_evaluate_tpt_gradient_alignment.py` | `runs/6_tpt_gradient_alignment/` | [Guide 6](guide/6_tpt_gradient_alignment.md) |
| 7 CE Probe Guided TTA | `configs/evaluation/7_ce_probe_tta.yaml` | `scripts/7_evaluate_ce_probe_tta.py` | `runs/7_ce_probe_tta/` | [Guide 7](guide/7_ce_probe_tta.md) |
| 8 TPT Prompt SVD | `configs/evaluation/8_tpt_prompt_svd.yaml` | `scripts/8_evaluate_tpt_prompt_svd.py` | `runs/8_tpt_prompt_svd/` | [Guide 8](guide/8_tpt_prompt_svd.md) |
| 9 TPT Prompt 矩阵保存 | `configs/evaluation/9_tpt_prompt_matrix.yaml` | `scripts/9_evaluate_tpt_prompt_matrix.py` | `runs/9_tpt_prompt_matrix/` | [Guide 9](guide/9_tpt_prompt_matrix.md) |
| 10 EM / CE 方向曲率 | `configs/evaluation/10_tpt_directional_curvature.yaml` | `scripts/10_evaluate_tpt_directional_curvature.py` | `runs/10_tpt_directional_curvature/` | [Guide 10](guide/10_tpt_directional_curvature.md) |
| 11 同一 EM 方向交叉目标测量 | `configs/evaluation/11_tpt_em_path.yaml` | `scripts/11_evaluate_tpt_em_path.py` | `runs/11_tpt_em_path/` | [Guide 11](guide/11_tpt_em_path.md) |
| 12 Delta Energy / Entropy | `configs/evaluation/12_delta_energy_and_entropy.yaml` | `scripts/12_evaluate_delta_energy_and_entropy.py` | `runs/12_delta_energy_and_entropy/` | [Guide 12](guide/12_delta_energy_and_entropy.md) |
| 13 多视图筛选准则与 TPT Loss 对比 | `configs/evaluation/13_tpt_loss_functions.yaml` | `scripts/13_evaluate_tpt_loss_functions.py` | `runs/13_tpt_loss_functions/` | [Guide 13](guide/13_tpt_loss_functions.md) |
| 14 多视图筛选准则排序相关性矩阵 | `configs/evaluation/14_entropy_energy_rank_correlation.yaml` | `scripts/14_evaluate_entropy_energy_rank_correlation.py` | `runs/14_entropy_energy_rank_correlation/` | [Guide 14](guide/14_entropy_energy_rank_correlation.md) |
| 15 Energy / Entropy 分箱准确率 | `configs/evaluation/15_energy_entropy_accuracy.yaml` | `scripts/15_evaluate_energy_entropy_accuracy.py` | `runs/15_energy_entropy_accuracy/` | [Guide 15](guide/15_energy_entropy_accuracy.md) |

## 文档索引

### 实验指南

- [0. 准备工作](guide/0_preparation.md)：Conda 环境、四个评测集、本地权重与样例可视化检查。
- [1. Pure CLIP Zero-shot](guide/1_clip_zero_test.md)：排名分布、排序预测概率、分组统计与独立重绘。
- [2. TPT 图像分类](guide/2_tpt_classification.md)：标准 episodic TPT 协议、参数优先级与多卡调度。
- [3. TPT 超参数消融](guide/3_tpt_ablations.md)：单配置自定义列表消融（视图筛选、初始提示词、LR、步数、模型与数据集）与自动维度匹配出图。
- [4. Data-wise LR TPT](guide/4_datawise_lr_tpt.md)：逐样本后验熵选 LR、多步轨迹与选择分布图。
- [5. TPT 状态转移统计](guide/5_tpt_transition_stats.md)：更新前后正误转移与 Entropy/CE 九宫格升降统计。
- [6. TPT 梯度对齐](guide/6_tpt_gradient_alignment.md)：raw gradient 与 AdamW 更新的 T/C 余弦、内积、范数分布及离线重建。
- [7. CE Probe Guided TTA](guide/7_ce_probe_tta.md)：共享带标签 CE probe 子空间与四种无标签目标更新协议。
- [8. TPT Prompt SVD](guide/8_tpt_prompt_svd.md)：context 与完整 77-token 矩阵更新前后的奇异值谱分析。
- [9. TPT Prompt 矩阵保存](guide/9_tpt_prompt_matrix.md)：初始/逐样本适应矩阵落盘与逐 token 向量正交性分析。
- [10. EM / CE 方向曲率](guide/10_tpt_directional_curvature.md)：中心差分方向曲率配对测量、FP64/FP32 数值边界与三联分布图。
- [11. 同一 EM 方向交叉目标测量](guide/11_tpt_em_path.md)：同一 EM 更新方向上的 EM/CE 斜率、曲率与实际步长交叉观测。
- [12. Delta Energy / Entropy](guide/12_delta_energy_and_entropy.md)：Top-n 边际自由能与截断熵在一步 TPT 前后的变化统计。
- [13. 多视图筛选准则与 TPT Loss 对比](guide/13_tpt_loss_functions.md)：7 类增广视图筛选凭据（`low_entropy` / `low_energy` / `high_delta_energy` / `low_delta_energy2` / `high_delta_energy2` 等）、12 种 Entropy / Energy / $\Delta$Energy₁ / $\Delta$Energy₂ 可微目标与 $\lambda$、`mask_p` 扫描，以及全视图排序一致性与筛选效果自动汇总。
- [14. 多视图筛选准则排序相关性矩阵](guide/14_entropy_energy_rank_correlation.md)：可自定义筛选规则与多 `n`（$\Delta E_1$）/ 多 `mask_p`（$\Delta E_2$）独立准则展开、按 `dataset → model → views → seed` 分层汇总与跨随机种子平均、圆角瓷砖热力相关矩阵，以及 `low_entropy` / `low_energy` 专项对比报告与横向总览/分视图数热力图。
- [15. Energy / Entropy 分箱准确率](guide/15_energy_entropy_accuracy.md)：原图 Energy、Normalized Energy、Entropy 与 Normalized Entropy 区间样本分布与 Zero-Shot 准确率。

### 机理分析与文献核查

- [Energy 视图筛选导致 TPT 性能下降的机理与统计分析](idea/experiments_analysis/13_energy_view_selection_analysis_20261211.md)：基于 ImageNet-A 全量 7,500 样本逐视图配对记录的自由能共模偏移、多类累加偏置与纠错/误伤分析。
- [两种 $\Delta$Energy 定义审查：当前代码实现 vs. NeurIPS 2025 原论文](idea/experiments_analysis/13_14_delta_energy_paper_vs_code_audit_20261212.md)：与 `arXiv:2510.11296` 正文/附录及官方开源代码的三方逐项对照。

### 工程与规范

- [统一输出目录规范](guide/output_layout.md)：产物目录层级、任务完成标记、独立重绘包与历史迁移工具。
- [统一绘图样式与全量重绘](guide/plotting_style.md)：Luojia × CityU 科研配色、图包样式键与全仓无模型重绘工具。
- [GitHub 同步](guide/github_sync.md)：受管代码/配置/文档提交流程与大体积资产忽略边界。

## 仓库目录结构

```text
configs/      # 正式评测与绘图 YAML 配置（evaluation/ 与 visualization/ 扁平编号对应）
data/         # 本地归档与解压数据集（.gitignore 忽略）
guide/        # 0–15 实验复现指南、输出规范、绘图样式与 Git 同步说明
idea/         # 文献调研、理论推导与实验机理审查笔记（含 experiments_analysis/）
models/       # 本地 CLIP 预训练权重（.gitignore 忽略）
runs/         # 正式实验产物（.gitignore 忽略）
scripts/      # 正式评测、独立绘图、离线重建与全量图包刷新入口
smoke_test/   # 小规模验证配置、专用夹具与索引（outputs/ 产物已忽略）
tests/        # 配置解析、调度生命周期、原图评测与绘图包单元测试
```
