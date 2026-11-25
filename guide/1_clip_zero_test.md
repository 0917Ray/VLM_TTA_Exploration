# 1. Pure CLIP Zero-shot 评测

冻结 OpenAI CLIP，使用单模板 `a photo of a {}.`，统计分类准确率、真实标签排名和预测概率。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`。安装项目后，`clip-evaluate` 与下文脚本入口的参数相同。

## 1. 配置与协议

评测配置：[1_clip_zero_shot.yaml](../configs/evaluation/1_clip_zero_shot.yaml)；绘图配置：[1_clip_zero_shot_plots.yaml](../configs/visualization/1_clip_zero_shot_plots.yaml)。

当前 YAML 启用四个数据集、`RN50` 和 `ViT-B/16`、seed `42`、`cuda:0–3`，统计到第 10 名；输出位于 `runs/1_clip_zero_shot/idea_rank_distribution/`。脚本内置默认数据集为 ImageNet-A，实际范围以 YAML 和 CLI 为准。

| 参数 | 含义 |
| --- | --- |
| `data_root`、`model_root` | 数据集父目录、checkpoint 目录 |
| `class_index`、`class_names` | ImageNet index/WNID 映射、prompt 类别名称 |
| `output_root`、`idea` | 基础输出目录；`idea` 非空时追加 `idea_<name>/` |
| `datasets` | 支持 `imagenetv2`、`imagenet-a`、`imagenet-r`、`imagenet-sketch` |
| `models` | 支持 `RN50`、`ViT-B/16` |
| `batch_size`、`num_workers` | 每个任务的 batch size 和 DataLoader worker 数；显存不足时降低 batch size，排错时 workers 设为 `0` |
| `devices` | 设备列表；每张 GPU 同时执行一个任务，CPU 检查用 `--devices cpu` |
| `prompt_template` | 必须包含类别名称占位符 `{}` |
| `seeds` | 默认 `[42]`；无随机增强，多 seed 结果相同，仅用于统一记录格式 |
| `top_k` | 同时统计排名与概率的前 k 项，默认 `10`；不能超过任一数据集的候选类别数 |
| `plot_config` | 绘图 YAML 路径，CLI 为 `--plot-config` |
| `limit`、`log_file` | 每个数据集的样本上限（`null` 为全部）、带时间戳日志的基础名称 |

配置优先级为内置默认值 < YAML < 显式 CLI；相对路径以仓库根目录解析，CLI 不改写 YAML。

图像使用 checkpoint 自带的 preprocess；类别名称来自 `class_names`。ImageNet-A/R 分别在各自 200 类中预测，V2/Sketch 使用完整 1000 类。Logits 为 `100 × normalized_image_features @ normalized_text_features.T`，转为 float32 后做 softmax；概率降序稳定排序，同值按候选类别全局索引升序排列。

每个模型和数据集分别运行 `all`、`correct`、`incorrect` 三个分组任务；后两者始终按 Top-1 正误划分。任务轮询分配至设备队列，同卡串行；单模型、单数据集有 3 个任务，双模型有 6 个。三个分组分别扫描相同范围，计算量约为一次推理的三倍；`limit` 对三个分组均取前 N 个样本。

## 2. 指标与图表

设分组为 $G$，真实标签排名为 $r_x$，排序概率为 $p_{(1)}(x)\ge p_{(2)}(x)\ge\cdots$。所有比例和均值均以本组样本数 $\lvert G\rvert$ 为分母：

| 图文件名（PNG/PDF） | `metrics` 值 / CSV 列 | 含义 |
| --- | --- | --- |
| `true_label_rank` | `exact` / `exact_ratio` | 真实标签恰好排第 m：$\#\{x\in G:r_x=m\}/\lvert G\rvert$ |
| `top_k_accuracy` | `cumulative` / `cumulative_ratio` | 真实标签位于前 m：$\#\{x\in G:r_x\le m\}/\lvert G\rvert$；等于前 m 项 `exact_ratio` 之和 |
| `mean_probability_by_rank` | `mean_probability` / `mean_probability` | 第 m 大概率均值 $\mu_m=\sum_{x\in G}p_{(m)}(x)/\lvert G\rvert$ |
| `top_k_probability_sum` | `cumulative_probability` / `cumulative_mean_probability` | 前 m 项概率均值之和 $S_m=\sum_{j=1}^{m}\mu_j$；不再除以 m |

横轴分别表示真实标签排名、前 k 个预测、预测概率排名、前 k 个预测；纵轴均用百分比。前两图衡量真实标签覆盖率，后两图衡量概率分配，每张图的第 m 大概率可来自不同类别。

例如两个样本的排序概率为 `[0.6, 0.3, 0.1]`、`[0.5, 0.3, 0.2]`，真实标签分别排第 1、3：

| 指标 | m=1 | m=2 | m=3 |
| --- | ---: | ---: | ---: |
| 精确标签排名比例 | 50% | 0% | 50% |
| Top-m accuracy | 50% | 50% | 100% |
| 第 m 大概率均值 | 55% | 30% | 15% |
| 前 m 项概率均值之和 | 55% | 85% | 100% |

Top-m accuracy 与概率累和没有固定大小关系；概率集中也可能预测错误。Top-k 截断后不重新归一化，只有覆盖全部候选类别时概率累和才必为 100%（允许浮点误差）。概率用 float64 按样本累加后除以总数，避免小 batch 权重偏差；这些统计复用各分组任务的推理。

| 分组 | 标签排名图的性质 | 概率图 |
| --- | --- | --- |
| `all` | 包含全部样本 | 使用全部样本的实际概率 |
| `correct` | 精确第 1 名为 100%，其余为 0%；累计各项为 100% | 不一定为 100% |
| `incorrect` | 精确/累计第 1 名为 0%；累计从第 2 名起可能大于 0% | 仍可能很高 |

空分组显示 `N/A`（JSON 为 `null`、CSV 留空），不按 0% 处理。标签排在前 k 名之外的样本仍保留在分母中，并单独报告数量和比例，因此精确排名柱之和可以小于 100%。

## 3. 小规模验证（Smoke test）

```bash
python scripts/1_evaluate_clip_zeroshot.py \
  --config configs/evaluation/1_clip_zero_shot.yaml \
  --models ViT-B/16 --datasets imagenet-a \
  --devices cuda:0 --seeds 42 \
  --batch-size 4 --num-workers 0 --limit 8 \
  --idea smoke --output-root smoke_test/outputs/1_clip_zero_shot
```

检查 `smoke_test/outputs/1_clip_zero_shot/idea_smoke/imagenet-a/<all|correct|incorrect>/ViT-B-16/` 的统计与四类图，以及 `summary/overview.md`。少量样本只验证流程。

## 4. 正式评测

```bash
python scripts/1_evaluate_clip_zeroshot.py \
  --config configs/evaluation/1_clip_zero_shot.yaml
```

临时缩小范围并使用新实验名：

```bash
python scripts/1_evaluate_clip_zeroshot.py \
  --config configs/evaluation/1_clip_zero_shot.yaml \
  --devices cuda:0 cuda:1 --models RN50 \
  --datasets imagenet-a imagenet-r --top-k 10 \
  --idea baseline_recheck
```

`idea: null` 直接使用 `output_root`。同一 idea 重跑会清理本流程的旧报告与图表，包括不再选择的数据集和旧版平铺结果；日志和无关文件保留。需要保留旧结果时使用新 idea。

## 5. 输出与结果读取

```text
<run_root>/
  resolved_config.yaml
  task_assignments.json
  run_<timestamp>.log
  <dataset>/<all|correct|incorrect>/<RN50|ViT-B-16>/
    results.{csv,json}
    rank_distribution.{csv,json,md}
    prediction_probability.{csv,json,md}
    plots/
      rank_distribution_data.csv
      rank_distribution_config.json
      plot_clip_rank_distribution.py
      <四类图>.{png,pdf}
  summary/
    overview.md
    results.{csv,json}
    average_results.{csv,json,md}
    rank_distribution.{csv,json,md}
    prediction_probability.{csv,json,md}
    plot_bundle/
      rank_distribution_data.csv
      rank_distribution_config.json
      plot_clip_rank_distribution.py
```

| 文件 | 内容 |
| --- | --- |
| `summary/overview.md` | 各模型/数据集/分组的样本数、标签前 k 比例、第 1 大概率均值、前 k 概率累和及详情链接；不混合不同数据集或分组 |
| `summary/results.*` | 每个模型/数据集/seed 的样本数、正确数、Top-1、候选类别数和设备；对应 `all/<model>/results.*` 另存该模型记录 |
| `summary/average_results.*` | 按模型和数据集计算 seed 均值、总体标准差、最小值和最大值；correct/incorrect 不作为重复实验计入 |
| `rank_distribution.*` | 逐排名计数、精确/累计比例、分组/总样本数、前 k 名之外的数量；CSV/JSON 同时含概率均值 |
| `prediction_probability.*` | `probability_sum`（各名次概率总和）、`mean_probability`、`cumulative_mean_probability` 及分组上下文 |
| `task_assignments.json`、`resolved_config.yaml` | 设备任务分配、本次生效配置 |

模型目录只包含自身数据，`summary/` 汇集全部任务。CSV/JSON 保留完整精度，准确率为 `0–1`；Markdown 显示百分比，如 `0.5147 → 51.4700%`。每个分组完成后更新其报告和总汇总，`all` 任务另更新准确率；全部完成后生成 `average_results.*` 和图表。概率 JSON 的 `complete` 与 Markdown 状态区分中间/完成统计；绘图失败保留统计结果供重试。

## 6. 绘图与独立重绘

评测后自动绘图，绘图 YAML 的 `enabled: false` 可关闭。`metrics` 可选上表中的任意子集；默认四类图均输出 PNG/PDF，统一颜色 `#BA6580`。样式参数：`figsize`、`dpi`、`pdf`、`transparent`、`bar_width`、`face_alpha`、`edge_alpha`、`edge_width`、`spine_width`、`font_size`、`value_labels`、`value_format`、`ylim`、`grid`、`title`。

默认标题为 `"{metric_title}\n{dataset} | {model} | {population_label} (n={samples})"`，第一行是上表图名对应的英文指标标题，第二行是数据集/模型/分组/样本数。还支持 `population`、`seed` 占位符；`All samples`、`Correct predictions`、`Incorrect predictions` 分别表示三个分组。

默认 `layout: "dataset_task_model"` 输出到 `<dataset>/<task>/<model>/plots/`，模型名中的 `/` 改为 `-`；旧 `dataset_task` 值也按三层结构处理。单模型绘图包使用 `layout: "flat"`。同模型/数据集/任务有多个 seed 时文件名追加 `_seed42` 等后缀；flat 布局有多模型或任务时再追加数据集、任务和模型，避免覆盖。

从保存的 CSV 重绘，无需运行 CLIP：

```bash
python scripts/1_plot_clip_rank_distribution.py \
  --config configs/visualization/1_clip_zero_shot_plots.yaml \
  --data runs/1_clip_zero_shot/idea_rank_distribution/summary/rank_distribution.csv \
  --output-root runs/1_clip_zero_shot/idea_rank_distribution
```

只画概率图可设置 `"metrics": ["mean_probability", "cumulative_probability"]`，并使用 `prediction_probability.csv`。旧 CSV 缺少概率均值时，需重新评测才能生成概率图；原有排名图仍可重绘，旧合并 CSV 也可按新布局出图。

每个 `plots/` 自带数据、有效配置和独立脚本。移动整个目录或修改图旁配置后，在该目录执行：

```bash
python plot_clip_rank_distribution.py --config rank_distribution_config.json
```

恢复全部图使用 `summary/plot_bundle/` 中的同名命令；默认输出到运行根目录，复制整个 run 后仍有效。若只移动全局绘图包，追加 `--output-root <新目录>`。

配置的 `data`、`output_root` 相对配置文件所在目录解析，CLI `--output-root` 优先；`source` 仅记录来源。独立绘图只需 Python 和 Matplotlib，读取 YAML 配置还需 PyYAML；无需 Torch、CLIP、权重或图像数据。
