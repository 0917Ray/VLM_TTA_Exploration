# 准备工作

准备评测所需的 Conda 环境（`clip`）、四个 ImageNet 变体数据集和本地 OpenAI CLIP 权重，并通过类别样例画廊验证图像与标签映射可正常读取。以下命令均在**仓库根目录**执行；开始前请确认本机已安装 Conda 及 `wget`、`curl`、`tar`、`unzip`、`sha256sum`，并预留约 **24 GB** 磁盘空间（下载归档约 11 GB、解压后数据约 12.3 GB、模型权重约 607 MB）。

输出目录与图片 `png/`、`pdf/` 分格式保存遵循 [统一输出目录规范](output_layout.md) 及 [逐任务输出与提前终止](output_layout.md#逐任务输出与提前终止)。后续各实验的验证配置与 fixture 位于 `smoke_test/`，验证输出统一写入 `smoke_test/outputs/`。

## 1. 创建环境

固定使用环境名 `clip`（后续所有实验指南均激活该名称）。若环境已存在，直接执行 `conda activate clip`；若首次在新终端无法激活，先运行 `conda init bash` 并重新打开终端：

```bash
conda create -n clip python=3.10 -y
conda activate clip
python -m pip install --upgrade pip
```

安装与本机驱动匹配的 PyTorch（以下以 CUDA 13.0 为例；其他 CUDA 版本或纯 CPU 环境请按 [PyTorch 官方选择器](https://pytorch.org/get-started/locally/) 替换）：

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu130
```

安装当前项目、OpenAI CLIP（固定提交版本）及可视化依赖：

```bash
python -m pip install 'setuptools<81'
python -m pip install --no-build-isolation -r requirements.txt
```

验证解释器路径、核心依赖、CUDA 设备与评测入口：

```bash
which python
python - <<'PY'
import clip
import matplotlib
import numpy
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())
print("NumPy:", numpy.__version__)
print("Matplotlib:", matplotlib.__version__)
PY

python scripts/1_evaluate_clip_zeroshot.py --help
```

成功判据：

- `which python` 指向 `.../envs/clip/bin/python`（而非 `base` 或系统 Python）；
- GPU 机器输出 `CUDA available: True` 且 `GPU count` 大于 `0`；
- `--help` 正常打印 zero-shot 评测 CLI 参数列表。

## 2. 数据集准备

四个评测集规模与本地目录约定如下：

| 数据集 | 类别目录格式 | 类别数 | 图像数 | 归档大小 | 解压后大小 |
| --- | --- | ---: | ---: | ---: | ---: |
| ImageNet-V2（MatchedFrequency） | 数字 `0`–`999` | 1,000 | 10,000 | 约 1.2 GB | 约 1.24 GB |
| ImageNet-A | WordNet ID（`n...`） | 200 | 7,500 | 约 656 MB | 约 0.68 GB |
| ImageNet-R | WordNet ID（`n...`） | 200 | 30,000 | 约 2.1 GB | 约 2.17 GB |
| ImageNet-Sketch | WordNet ID（`n...`） | 1,000 | 50,889 | 约 7.1 GB | 约 8.17 GB |

先创建归档与原始数据目录：

```bash
mkdir -p data/downloads data/raw
```

### ImageNet-V2

```bash
wget -c -O data/downloads/imagenetv2-matched-frequency.tar.gz \
  'https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz'
mkdir -p data/raw/imagenetv2
tar -xzf data/downloads/imagenetv2-matched-frequency.tar.gz -C data/raw/imagenetv2
mv data/raw/imagenetv2/imagenetv2-matched-frequency-format-val/* data/raw/imagenetv2/
rmdir data/raw/imagenetv2/imagenetv2-matched-frequency-format-val
```

### ImageNet-A

```bash
wget -c -O data/downloads/imagenet-a.tar \
  'https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar'
mkdir -p data/raw/imagenet-a
tar -xf data/downloads/imagenet-a.tar -C data/raw/imagenet-a
mv data/raw/imagenet-a/imagenet-a/* data/raw/imagenet-a/
rmdir data/raw/imagenet-a/imagenet-a
```

### ImageNet-R

```bash
wget -c -O data/downloads/imagenet-r.tar \
  'https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar'
mkdir -p data/raw/imagenet-r
tar -xf data/downloads/imagenet-r.tar -C data/raw/imagenet-r
mv data/raw/imagenet-r/imagenet-r/* data/raw/imagenet-r/
rmdir data/raw/imagenet-r/imagenet-r
```

### ImageNet-Sketch

通过 [Hugging Face 镜像归档](https://huggingface.co/datasets/nateraw/imagenet-sketch-data/resolve/main/ImageNet-Sketch.zip) 下载、校验 SHA-256 并解压：

```bash
curl -L --fail --retry 5 --retry-delay 10 -C - \
  -o data/downloads/imagenet-sketch-hf.zip \
  'https://huggingface.co/datasets/nateraw/imagenet-sketch-data/resolve/main/ImageNet-Sketch.zip'

printf '%s  %s\n' \
  '4d3ce6b82a7c48aabf14aeac105eb533e75707f152cc858f55bfc022031a72ed' \
  'data/downloads/imagenet-sketch-hf.zip' | sha256sum -c -

mkdir -p data/raw/imagenet-sketch
unzip -q data/downloads/imagenet-sketch-hf.zip -d data/raw
mv data/raw/sketch/* data/raw/imagenet-sketch/
rmdir data/raw/sketch
```

### 校验目录结构

解压整理后，每个数据集根目录下必须直接为类别子目录：

```text
data/raw/imagenetv2/0/...                 # 1000 个数字类别目录
data/raw/imagenet-a/n01498041/...         # 200 个 WNID 目录
data/raw/imagenet-r/n01443537/...         # 200 个 WNID 目录
data/raw/imagenet-sketch/n01440764/...    # 1000 个 WNID 目录
```

核对四个数据集的一级类别目录数量：

```bash
for dataset in imagenetv2 imagenet-a imagenet-r imagenet-sketch; do
  printf '%-18s ' "$dataset"
  find "data/raw/$dataset" -mindepth 1 -maxdepth 1 -type d | wc -l
done
```

预期输出：

```text
imagenetv2         1000
imagenet-a         200
imagenet-r         200
imagenet-sketch    1000
```

## 3. 下载 CLIP 权重

下载 `RN50` 与 `ViT-B/16` 预训练权重至本地 `models/`（后续实验直接离线加载）：

```bash
mkdir -p models
python - <<'PY'
import clip

for name in ("RN50", "ViT-B/16"):
    clip.load(name, device="cpu", download_root="models")
PY
```

核对权重文件：

```bash
ls -lh models/RN50.pt models/ViT-B-16.pt
```

模型参数与本地文件对照（确认文件非空且大小匹配）：

| 配置模型名 | 本地权重路径 | 预期文件大小 |
| --- | --- | ---: |
| `RN50` | `models/RN50.pt` | 约 256 MB |
| `ViT-B/16` | `models/ViT-B-16.pt` | 约 351 MB |

## 4. 小规模验证（Smoke test）

在仓库根目录、`clip` 环境中，先抽取 ImageNet-A 的 2 个类别验证数据读取、类别映射与图片分目录导出：

```bash
conda activate clip
python scripts/0_visualize_datasets.py \
  --config configs/visualization/0_datasets.yaml \
  --datasets imagenet-a --num-classes 2 --rows 1 \
  --output-root smoke_test/outputs/0_dataset_visualizations
```

成功判据：

- 终端输出 `[SUCCESS] imagenet-a: saved 2 classes to ...`；
- 生成 `smoke_test/outputs/0_dataset_visualizations/run_<id>/metadata/COMPLETED.json`、`metadata/resolved_config.yaml`；
- 生成 `imagenet-a/plots/png/contact_sheet.png` 与 `imagenet-a/plots/pdf/contact_sheet.pdf`，图像可正常打开且类别标题正确。

随后执行 [Zero-shot 小规模验证](1_clip_zero_test.md#3-小规模验证smoke-test)，确认 CLIP 权重加载、GPU 推理与指标落盘全链路正常（小样本指标仅用于验证流程）。

## 5. 全量数据集可视化

为全部四个数据集各生成随机 10 个类别的样例画廊（每完成一个数据集立即保存其 PNG/PDF）：

```bash
python scripts/0_visualize_datasets.py \
  --config configs/visualization/0_datasets.yaml
```

产物位于 `runs/0_dataset_visualizations/run_<id>/`：包含 `metadata/resolved_config.yaml`、`metadata/COMPLETED.json`，以及各 `<dataset>/plots/png/contact_sheet.png` 和 `<dataset>/plots/pdf/contact_sheet.pdf`。该步骤仅用于人工核验输入图像质量，不产生分类评测指标。

## 6. 正式评测入口

准备工作验证通过后，进入各实验指南运行正式实验（例如 [Zero-shot 正式评测](1_clip_zero_test.md#4-正式评测) 或 [TPT 正式评测](2_tpt_classification.md#4-正式评测)）。正式评测使用对应 `configs/evaluation/` 下的配置并将结果写入 `runs/<workflow>/`，完成标志与结果读取方式以相应指南为准。
