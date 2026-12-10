# 统一绘图样式与全量重绘

所有绘图入口使用 `scripts/publication_style.py`，对应更新后的 `plot-bar-charts`、`plot-training-curves`、`plot-scientific-figures` 和 `scientific-color-system` 四个 skill。实验的数值、误差定义、分组及筛选逻辑仍由各自脚本管理。

## 样式约定

- 主线采用 Luojia 深绿 `#004E51`、CityU 酒红 `#971B49`，其他曲线使用 `#4C79A2`、`#BE8747`、`#80587E`。训练/更新前后谱线统一使用浅心圆点，并错开同横坐标标记。
- 分组比较采用 `#9BBEC0 → #4C79A2 → #CC95A1 → #80587E → #971B49`；最高准确率采用酒红 `#971B49` 高亮（`0.52` 白底混色后 `#C988A0`），其余采用浅青绿 `#9BBEC0`（`0.52` 白底混色后 `#CBDDDE`）。所有柱状图（含分布、正负方向和状态转移）中的自定义绿色与红色均统一对齐为 `#9BBEC0` 与 `#971B49`（`0.52` 白底混色），折线与文字标签继续使用高对比度深绿 `#004E51` 与酒红 `#971B49`。
- 柱面先与纯白混色，再以不透明颜色绘制；曲线标记同样使用白底混色，避免网格透灰和线条穿过圆心。
- 四侧边框统一为 2.5 pt 矿物墨色，刻度向内，主网格为浅色虚线。PNG 为 300 DPI，PDF 使用透明背景与 Type-42 字体。
- 准确率方法比较用五角星标明最高结果，支持并列；误差条存在时，星标位于误差条上方。分布频数、状态比例和能量变化没有默认的优劣方向，因此不标“最佳”。
- 重叠直方图使用轮廓，以免不透明填充遮住另一组样本。矩阵使用圆角瓷砖、统一深色粗体数字；概率/百分比矩阵保留原有顺序色带与数值范围，不将其改称相关性。

## 配置与独立重绘

原有各实验 YAML/JSON 配置继续可用，数据路径相对于配置文件。每个图包内都有绘图脚本和同版本 `publication_style.py`，复制整个目录即可脱离仓库重绘。数据集画廊另含 `gallery_data.csv` 和 `assets/` 中的所选缩略图，不需要原始数据集。

通用视觉控制位于 `publication` 节，完整有效值会保存在独立图包配置内。此节优先控制最终渲染；其余参数如图尺寸、坐标范围、系列颜色、标签和误差条继续由各实验配置管理。

```yaml
publication:
  transparent: true
  spine_width: 2.5
  frame_color: '#283236'
  grid_color: '#DCE3E5'
  grid_alpha: 0.80
  minor_grid_alpha: 0.0
  bar_knockout: true
  bar_edge_color: '#182024'
  bar_edge_width: 1.95
  grouped_edge_width: 1.70
  histogram_outline: true
  marker: o
  marker_size: 5.8
  marker_face_alpha: 0.30
  marker_edge_width: 1.65
  marker_knockout: true
  stagger_markers: true
  x_margin: 0.022
  rounded_tiles: true
  tile_size: 0.82
  tile_rounding: 0.12
  tile_edge_width: 1.60
  tile_glaze: 0.54
  best_star: false
  higher_is_better: true
  star_size: 9.0
  star_inner_ratio: 0.50
  star_offset_points: 19.0
```

以上字段均参与渲染，并在读数据前检查拼写、类型和数值范围。柱面混色强度使用原有 `bars.face_alpha` / `bar.face_alpha`，曲线标记混色强度使用 `publication.marker_face_alpha`。矩阵相关选项只对已有二维矩阵图生效；画廊的 RGB 图像不受影响。

例如复制一个实验 15 的 `plots/` 到任意位置后：

```bash
conda activate clip
python /path/to/plots/plot_energy_entropy_accuracy.py --config /path/to/plots/plot_config.yaml
```

修改图包配置后，直接运行图包内脚本；不要使用全量迁移工具来保留个人风格修改，因为迁移工具会重新应用本项目标准样式。

## 全量重绘与审计

在项目根目录、`clip` Conda 环境执行：

```bash
conda activate clip
# 只盘点，输出图包清单和未覆盖图片，不改动文件。
python scripts/redraw_all_plots.py --roots runs smoke_test/outputs

# 更新脚本和配置，并使用已保存图表数据重绘；并行度可调。
python scripts/redraw_all_plots.py --apply --jobs 8 \
  --report-dir smoke_test/outputs/plot_style_refresh/new_refresh

# 针对某个实验或运行重绘。
python scripts/redraw_all_plots.py --apply --roots runs \
  --match /15_energy_entropy_accuracy/ --jobs 4

# 仅重试审计报告中的失败项。
python scripts/redraw_all_plots.py --apply \
  --retry-report smoke_test/outputs/plot_style_refresh/new_refresh/report.json
```

工具仅使用 CPU。报告含每个图包的状态、PNG/PDF 数量、数据 SHA-256、日志路径和未覆盖图片清单；CSV/JSONL 内容如被旧脚本改写，会恢复原字节并标为失败。原脚本与配置归档在报告目录的 `previous_inputs/`，仅对实际图包进行修改，不触碰实验的 `metrics/`、`predictions/` 或模型权重。

部分历史实验使用旧版 selected-view 测量，当前实验则要求 original-view 测量。迁移时这些历史图包沿用其原独立脚本的数据校验、字段和标题，只替换导出层，并用注释标识历史 schema；不会将旧测量重标为 original-view。新实验入口仍执行当前 original-view 校验。

本次重绘的最终审计报告见 `smoke_test/outputs/plot_style_refresh/completion.json`；代表性图片索引见同目录的 `review.md`。
