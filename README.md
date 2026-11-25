# VLM CLIP Adaptation Experiments

本仓库以 OpenAI CLIP RN50 和 ViT-B/16 为基础，在四个 ImageNet 变体上评测 zero-shot 与标准 TPT，并研究低熵视图选择、学习率、更新步数、逐样本学习率选择、TPT 状态转移及 entropy 与监督 CE 的梯度对齐。实验工作流和结果见下文。

## 从零开始

先克隆仓库并进入项目目录；后续命令均从该目录执行：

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

先按机器的 CUDA 版本安装 PyTorch。CUDA 13.0 的示例为：

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu130
python -m pip install 'setuptools<81'
python -m pip install --no-build-isolation -r requirements.txt
clip-evaluate --help
```

其他 CUDA 或 CPU 环境请使用 [PyTorch 官方安装命令](https://pytorch.org/get-started/locally/)。完整说明见[准备工作](guide/0_preparation.md)。

### 2. 准备数据和权重

准备四个数据集；下表为当前本地数据的规模（大小为解压后约值）：

| 数据集 | 简介 | 类别数 | 图像数 | 文件大小 |
| --- | --- | ---: | ---: | ---: |
| ImageNet-V2（MatchedFrequency） | 重新采集的 ImageNet 测试集 | 1,000 | 10,000 | 约 1.24 GB |
| ImageNet-A | 易使 ImageNet 分类器误判的自然图像 | 200 | 7,500 | 约 0.68 GB |
| ImageNet-R | 艺术创作、卡通等非照片风格图像 | 200 | 30,000 | 约 2.17 GB |
| ImageNet-Sketch | 对应 ImageNet 类别的素描图像 | 1,000 | 50,889 | 约 8.17 GB |

数据集根目录必须直接包含类别目录：

```text
data/raw/imagenetv2/<0-999>/...
data/raw/imagenet-a/<wnid>/...
data/raw/imagenet-r/<wnid>/...
data/raw/imagenet-sketch/<wnid>/...
```

下载与解压命令见[准备工作](guide/0_preparation.md#2-数据集准备)。可生成每个数据集随机 10 个类别、每类 1 张图像的标注拼图：

```bash
python scripts/0_visualize_datasets.py --config configs/visualization/0_datasets.yaml
```

拼图输出到 `runs/0_dataset_visualizations/`。下载 CLIP 权重：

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

后续评测从上述本地权重加载模型，无需重新下载。

### 3. 运行 smoke test

Smoke test 的专用脚本、fixture 和专用配置统一放在 `smoke_test/`，所有结果写入 `smoke_test/outputs/<工作流>/`；复用正式评测入口时，通过 `--output-root` 指向该目录。各 guide 的小规模验证命令均遵循此约定。

先用一张 GPU、少量样本验证完整 TPT 管线：

```bash
python scripts/2_evaluate_tpt.py \
  --config configs/evaluation/2_tpt_classification.yaml \
  --models ViT-B/16 --datasets imagenet-a \
  --devices cuda:0 --seeds 42 --num-workers 0 \
  --views 8 --selection-fraction 0.25 --limit 8 \
  --output-root smoke_test/outputs/2_tpt_classification --idea smoke
```

结果位于 `smoke_test/outputs/2_tpt_classification/idea_smoke/`，包含 `seed_42/` 和 `summary/`。其他工作流的路径与命令见 [smoke test 目录说明](smoke_test/README.md)及对应 guide；这些小规模结果仅验证流程，不能作为正式实验结论。

### 4. 运行实验

工作流映射如下；实际模型、数据集、seeds 和实验网格始终以对应 YAML 与运行生成的 `resolved_config.yaml` 为准。

| 工作流 | 配置 | 执行入口 | 输出根目录 |
| --- | --- | --- | --- |
| Pure CLIP zero-shot | `configs/evaluation/1_clip_zero_shot.yaml` | `clip-evaluate` | `runs/1_clip_zero_shot/`；设置 `idea` 时追加 `idea_<name>/` |
| 标准 TPT | `configs/evaluation/2_tpt_classification.yaml` | `scripts/2_evaluate_tpt.py` | `runs/2_tpt_classification/` |
| 低熵视图消融 | `configs/evaluation/3_tpt_selection_fraction_ablation.yaml` | `scripts/3_evaluate_tpt_selection_ablation.py` | `runs/3_tpt_selection_fraction_ablation/` |
| 一步 LR 消融 | `configs/evaluation/4_tpt_lr_ablation.yaml` | `scripts/4_evaluate_tpt_lr_ablation.py` | `runs/4_tpt_lr_ablation/` |
| LR × Steps 消融 | `configs/evaluation/5_tpt_lr_steps_ablation.yaml` | `scripts/5_evaluate_tpt_lr_steps_ablation.py` | `runs/5_tpt_lr_steps_ablation/` |
| Data-wise LR TPT | `configs/evaluation/6_datawise_lr_tpt.yaml` | `scripts/6_evaluate_datawise_lr_tpt.py` | `runs/6_datawise_lr_tpt/` |
| TPT 状态转移统计 | `configs/evaluation/7_tpt_transition_stats.yaml` | `scripts/7_evaluate_tpt_transition_stats.py` | `runs/7_tpt_transition_stats/` |
| TPT 梯度对齐 | `configs/evaluation/8_tpt_gradient_alignment.yaml` | `scripts/8_evaluate_tpt_gradient_alignment.py` | `runs/8_tpt_gradient_alignment/` |
| CE Probe Guided TTA | `configs/evaluation/9ce_probe_tta.yaml` | `scripts/9_evaluate_ce_probe_tta.py` | `runs/9ce_probe_tta/` |
| TPT Prompt SVD | `configs/evaluation/10_tpt_prompt_svd.yaml` | `scripts/10_evaluate_tpt_prompt_svd.py` | `runs/10_tpt_prompt_svd/` |
| TPT Prompt 矩阵保存 | `configs/evaluation/11_tpt_prompt_matrix.yaml` | `scripts/11_evaluate_tpt_prompt_matrix.py` | `runs/11_tpt_prompt_matrix/` |

Pure CLIP zero-shot（安装后提供 `clip-evaluate` 命令）：

```bash
clip-evaluate \
  --config configs/evaluation/1_clip_zero_shot.yaml
```

仓库脚本 `python scripts/1_evaluate_clip_zeroshot.py ...` 调用同一实现，参数完全一致。
Zero-shot 可在 YAML 中设置 `idea`，或临时传入 `--idea <name>`；同名 `idea` 重跑会替换该目录的结果文件，详细规则见 [Pure CLIP Zero-shot](guide/1_clip_zero_test.md)。
当前 YAML 在四个 ImageNet 变体上使用 seed 42，按“模型 × 数据集 × 全部/分类正确/分类错误”分组分配到 GPU 0–3，输出正确标签的精确排名与累计 Top-m 比例，以及第 m 大预测概率的样本均值与前 m 项均值累和（默认 m=1,…,10）。结果保存为 `rank_distribution.md`、`prediction_probability.md` 和统一颜色柱状图。`--datasets`、`--top-k`、`--devices` 可覆盖默认值；绘图配置为 `configs/visualization/1_clip_zero_shot_plots.yaml`，支持从保存的 CSV 独立重绘。
输出按 `<run_root>/<数据集>/<all|correct|incorrect>/<模型>/` 分开，模型目录为 `RN50`、`ViT-B-16`，图表位于各模型的 `plots/`；独立的 `summary/` 保存完整汇总、`overview.md` 索引和全局重绘包。

标准 TPT（64 views、最低熵 10%、Top-1 至 Top-5）：

```bash
python scripts/2_evaluate_tpt.py \
  --config configs/evaluation/2_tpt_classification.yaml
```

低熵视图 count 消融、Only origin、CLIP zero-shot 基线和自动绘图：

```bash
python scripts/3_evaluate_tpt_selection_ablation.py \
  --config configs/evaluation/3_tpt_selection_fraction_ablation.yaml
```

一步 TPT 的 learning-rate 消融（10 个 LR，`weight_decay: 0.01`）：

```bash
python scripts/4_evaluate_tpt_lr_ablation.py \
  --config configs/evaluation/4_tpt_lr_ablation.yaml
```

Learning rate 与更新步数的二维消融（7 个 LR × 10 个步数，`weight_decay: 0.05`）：

```bash
python scripts/5_evaluate_tpt_lr_steps_ablation.py \
  --config configs/evaluation/5_tpt_lr_steps_ablation.yaml
```

逐样本遍历候选 LR、按 post-update entropy 选择并绘制 LR 比例与正确率：

```bash
python scripts/6_evaluate_datawise_lr_tpt.py \
  --config configs/evaluation/6_datawise_lr_tpt.yaml
```

Data-wise LR TPT 将一个完整任务定义为 `seed × model × dataset × selection setting × step setting`，每张 GPU 同时最多运行一个完整任务。每个 seed 会生成独立 summary 和图表，顶层 summary 同时保存逐 seed 结果与跨 seed 平均值；完整说明见 [Data-wise LR TPT](guide/6_datawise_lr_tpt.md)。

统计 TPT 前后的正确/错误转移，以及 entropy 与真实标签 cross-entropy 的升降组合：

```bash
python scripts/7_evaluate_tpt_transition_stats.py \
  --config configs/evaluation/7_tpt_transition_stats.yaml
```

默认运行 ImageNet-A、ViT-B/16、seed 123 和 LR 0.003，并自动生成两张四分类柱状图。多数据集、多 LR 和多 seed 会展开为独立完整任务并轮询分配到配置的 GPU；协议、smoke test 和输出说明见 [TPT 状态转移统计](guide/7_tpt_transition_stats.md)。

比较 one-step TPT entropy 与监督 cross-entropy 的 raw gradient 和 AdamW 实际参数更新：

```bash
python scripts/8_evaluate_tpt_gradient_alignment.py \
  --config configs/evaluation/8_tpt_gradient_alignment.yaml
```

脚本内置默认值是 ImageNet-A、ViT-B/16、seed 123、LR 0.003。当前 `configs/evaluation/8_tpt_gradient_alignment.yaml` 将数据集扩展为 ImageNetV2、ImageNet-A、ImageNet-R 和 ImageNet-Sketch，共四个任务，分配至 `cuda:0` 至 `cuda:3`；分别导出 raw/update norm、cosine、内积分布及按初始正确/错误分组的统计和图。实验定义、smoke test 与结果解释见 [TPT 梯度对齐](guide/8_tpt_gradient_alignment.md)。

若已有完整 run，只需重算统计和重画图，可运行 `python scripts/8_rebuild_tpt_gradient_alignment.py --run-dir 'runs/8_tpt_gradient_alignment/<idea>/<run_id>'`。它直接读取保存的逐样本指标，不执行模型推理或梯度计算。每种 raw/update 设定输出九宫格图，以及按 norm、cosine、dot 分开的三张横向三联图；cosine/dot 图在零线两侧标出正负占比，norm 图解释 T/C 颜色。统计表包含全部 8 个指标的正、负、精确零和 `|x| < 0.0001` 近零计数。

低熵视图消融的结果位于：

```text
runs/3_tpt_selection_fraction_ablation/idea_count_ablation_zero_shot/summary/
```

图中横轴依次包含 `CLIP zero-shot`、`Only origin` 和 count/fraction 筛选设置。详细配置见[TPT Selection Fraction 消融](guide/3_tpt_selection_fraction_ablation.md)。

## 评测协议

- 文本类别名称来自 `configs/evaluation/imagenet_classes_tpt.json`。
- ImageNet-A/R 只在各自 200 个候选类别中预测。
- ImageNet-V2/Sketch 使用完整 1000 类。
- TPT 只更新 prompt 上下文 token；每张测试图像结束后重置。
- TPT 同时记录更新后的 Top-k 和首次更新前、原图中心裁剪上的 CLIP zero-shot Top-k。

## CE Probe Guided TTA

实验 9 使用带标签的 CE probe 集构造固定的 prompt 参数子空间和方向规则，比较普通 EM、子空间投影、对齐方向筛选和冲突方向翻转四种 TTA 协议。目标样本仅使用 EM 梯度更新，目标标签只用于评估。

```bash
python scripts/9_evaluate_ce_probe_tta.py \
  --config configs/evaluation/9ce_probe_tta.yaml
```

在 YAML 中编辑 `datasets`、`models`、`devices` 和 `seeds`，即可运行选定的组合。结果保存在 `runs/9ce_probe_tta/`；配置验证、完整运行、结果读取和重绘命令见 [CE Probe Guided TTA](guide/9ce_probe_tta.md)。

## TPT Prompt SVD

TPT 前后 prompt 奇异值分析支持可学习 context 矩阵与固定类别的完整文本输入矩阵，保存逐样本完整谱、按 seed 随机选取 m 个样本的前 k 项对比图，以及整个数据集的逐 rank 平均对比图：

```bash
python scripts/10_evaluate_tpt_prompt_svd.py \
  --config configs/evaluation/10_tpt_prompt_svd.yaml
```

默认绘图 `m=5`、`k=50`；默认 context 只有 4 个 token，因此实际显示 4 项。`--matrix-scope full_prompt` 切换到完整 77-token 输入矩阵。修改 m/k 或抽样 seed 可以直接从保存的数据重绘；协议和命令见 [TPT Prompt SVD](guide/10_tpt_prompt_svd.md)。

## TPT Prompt 矩阵保存

实验 11 沿用标准 episodic TPT，记录实际优化的 `prompt_learner.ctx` 形状，保存共享初始矩阵和每张图像适应后的矩阵。默认 `a photo of a` 在 RN50、ViT-B/16 中均为 `4 × 512`。

```bash
python scripts/11_evaluate_tpt_prompt_matrix.py \
  --config configs/evaluation/11_tpt_prompt_matrix.yaml
```

配置逐项竖排并附中文注释。同时按 token 分别保存初始/逐样本适应向量，并记录每个 token 的更新量、token 本身及更新向量的两两余弦相似度；已有矩阵可以不重跑 TPT 直接导出。读取方式、样本索引和小规模验证见 [实验 11](guide/11_tpt_prompt_matrix.md)。

## 已记录的 Zero-shot Top-1

下表是 2026-11-18 使用单模板 `a photo of a {}.`、seed `44`、两个模型与四个数据集完成评测时的结果快照。当前版本将准确率汇总写入 `<run_root>/summary/average_results.md`，其中 `<run_root>` 为 `runs/1_clip_zero_shot/` 或设置 `idea` 后的 `runs/1_clip_zero_shot/idea_<name>/`。重跑不会自动改写下表，请以对应运行目录中的 CSV、JSON 和 Markdown 为准。

| 模型 | ImageNet-V2 | ImageNet-A | ImageNet-R | ImageNet-Sketch |
| --- | ---: | ---: | ---: | ---: |
| CLIP-RN50 | 51.4700% | 21.8800% | 56.1533% | 33.3608% |
| CLIP-ViT-B/16 | 60.8900% | 47.8400% | 73.9867% | 46.0885% |

## 已验证的 Data-wise LR TPT 结果

在 ImageNet-A、ViT-B/16、64 views、最低 entropy 的 1 个 view、one-step AdamW、`weight_decay=0.01` 和 seeds `42, 123` 下，逐样本在 9 个候选 LR 中按 post-update entropy 选择，得到：

| 方法 | Top-1 | Top-5 | Seeds | 不确定性 |
| --- | ---: | ---: | ---: | --- |
| CLIP zero-shot | 47.8800% | 78.1600% | 2 | 两个 seed 相同 |
| Data-wise LR TPT | 55.5000% | 81.1333% | 2 | sample standard deviation：Top-1 `0.2734 pp`，Top-5 `0.0754 pp` |

该结果只描述上述已完成协议，不代表其他模型、数据集、selection 设置或多步设置。测试标签不参与 LR 选择。

## 已完成的梯度对齐结果

在 ImageNet-A、ViT-B/16、seed 123、LR 0.003 的 7,500 张图像上，比较 entropy 与监督 CE 的 raw gradient 及一步 AdamW 参数更新。下表为 cosine 均值；负值比例表示 cosine 小于 0 的样本占比。完整统计保存在本地 `runs/8_tpt_gradient_alignment/run_20261116_102743_098362/summary/summary.md`。

| 更新前分组 | 样本数 | Raw cosine | Raw 负值比例 | Update cosine | Update 负值比例 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全部 | 7,500 | 0.4348 | 30.61% | 0.4150 | 30.44% |
| 预测正确 | 3,586 | 0.8681 | 5.02% | 0.7938 | 4.94% |
| 预测错误 | 3,914 | 0.0378 | 54.06% | 0.0678 | 53.81% |

## 文档

- [准备工作](guide/0_preparation.md)：环境、数据、权重和数据可视化。
- [Pure CLIP Zero-shot](guide/1_clip_zero_test.md)：协议、smoke test、正式运行和输出。
- [TPT 图像分类](guide/2_tpt_classification.md)：标准 TPT、参数和结果结构。
- [TPT Selection Fraction 消融](guide/3_tpt_selection_fraction_ablation.md)：fraction/count、Only origin、Top-k、zero-shot 类别和重绘。
- [TPT Learning-rate 消融](guide/4_tpt_lr_ablation.md)：固定一步更新，单独扫描 LR 并生成准确率曲线和柱状图。
- [TPT LR × Steps 消融](guide/5_tpt_lr_steps_ablation.md)：联合扫描 LR 与更新步数，生成逐 LR 曲线、最佳步数和热力图。
- [Data-wise LR TPT](guide/6_datawise_lr_tpt.md)：逐样本 entropy LR 选择、多步轨迹、逐样本记录、LR 比例与正确率绘图。
- [TPT 状态转移统计](guide/7_tpt_transition_stats.md)：一步 TPT 前后正确性转移、entropy/监督 CE 转移、多 GPU 调度和柱状图重绘。
- [TPT 梯度对齐](guide/8_tpt_gradient_alignment.md)：raw gradient 与 AdamW 实际 update 的 T/C 对齐、分组统计和分布图。
- [CE Probe Guided TTA](guide/9ce_probe_tta.md)：CE probe 子空间、四种 EM 更新协议、多 GPU 调度、结果统计和绘图。
- [TPT Prompt SVD](guide/10_tpt_prompt_svd.md)：两种 prompt matrix 的逐点完整谱、随机 m 点对比、全数据均值与独立重绘。
- [TPT Prompt 矩阵保存](guide/11_tpt_prompt_matrix.md)：实际优化形状、初始/逐样本适应矩阵与读取示例。
- [GitHub 同步](guide/github_sync.md)：只同步代码、配置和文档。

## 目录

```text
configs/   # 正式评测和绘图 YAML 配置；类别名称与索引保留为 JSON 数据
data/      # 本地数据，不提交 Git
guide/     # 运行协议、参数、smoke test、输出和重绘说明
models/    # 本地 CLIP 权重，不提交 Git
runs/      # 正式实验输出，不提交 Git
scripts/   # 正式评测、绘图和可视化入口；smoke test 可复用
smoke_test/
  README.md # smoke test 路径约定与 guide 索引
  *.py      # 专用验证脚本、子进程 fixture；专用配置也放此处
  outputs/  # 所有 smoke test 的结果，按工作流分目录，不提交 Git
tests/     # 配置、调度、汇总和数值一致性单元测试
```

`configs/` 中的参数配置统一使用 YAML：对需说明的参数添加中文注释，省略直观字段和重复说明；多值参数逐行列出，注释按块对齐。类别名称、类别索引 JSON 是数据文件；已生成的 JSON 重绘配置仍可使用，读取 YAML 需要 PyYAML。
