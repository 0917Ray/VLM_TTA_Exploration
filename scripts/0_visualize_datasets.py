"""Create class-balanced sample galleries for ImageNet and its variants."""

import argparse
import json
import math
import random
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, UnidentifiedImageError
from tqdm import tqdm
import yaml

from artifact_paths import new_execution, writable
from overall_progress import OverallProgress


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/visualization/0_datasets.yaml"
DATASETS = ("imagenet", "imagenetv2", "imagenet-a", "imagenet-r", "imagenet-sketch")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CONFIG_KEYS = {
    "data_root", "output_root", "datasets", "num_classes", "rows", "seed",
    "dpi", "figsize", "font_size", "title_font_size", "border_width",
    "border_color", "pad_inches", "class_index", "show_title", "title_pad",
    "show_figure_title", "figure_title_pad", "publication",
}


def figure_output_path(path: Path) -> Path:
    """Keep PNG/PDF in sibling format folders, including portable redraw bundles."""
    path = Path(path)
    root = path.parent.parent if path.parent.name in {"png", "pdf"} else path.parent
    destination = root / path.suffix.lower().lstrip(".") / path.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        super().error(f"[FAIL] {message}")


def parse_args(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--class-index", type=Path)
    parser.add_argument("--num-classes", type=int)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--dpi", type=int)
    parser.add_argument("--figsize", type=float, nargs=2)
    parser.add_argument("--font-size", type=float)
    parser.add_argument("--title-font-size", type=float)
    parser.add_argument("--show-title", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--title-pad", type=float)
    parser.add_argument("--show-figure-title", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--figure-title-pad", type=float)
    parser.add_argument("--border-width", type=float)
    parser.add_argument("--border-color")
    parser.add_argument("--pad-inches", type=float)
    cli = parser.parse_args(argv)

    config_path = cli.config if cli.config.is_absolute() else Path.cwd() / cli.config
    try:
        with config_path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream) or {}
    except OSError as error:
        parser.error(f"Cannot read config {config_path}: {error}")
    if not isinstance(config, dict):
        parser.error("Config must contain a YAML mapping")
    unknown = set(config) - CONFIG_KEYS
    if unknown:
        parser.error(f"Unknown config keys: {', '.join(sorted(unknown))}")

    values = {
        "data_root": "data/raw",
        "output_root": "runs/0_dataset_visualizations",
        "class_index": "configs/visualization/imagenet_class_index.json",
        "datasets": list(DATASETS),
        "num_classes": 10,
        "rows": 2,
        "seed": 42,
        "dpi": 180,
        "figsize": [15, 7],
        "font_size": 10,
        "title_font_size": 14,
        "show_title": True,
        "title_pad": 3,
        "show_figure_title": True,
        "figure_title_pad": 8,
        "border_width": 2.2,
        "border_color": "#283236",
        "pad_inches": 0.12,
    }
    values.update(config)
    for key in CONFIG_KEYS:
        override = getattr(cli, key, None)
        if override is not None:
            values[key] = override
    for key in ("data_root", "output_root", "class_index"):
        path = Path(values[key])
        values[key] = path if path.is_absolute() else PROJECT_ROOT / path

    if not values["datasets"] or any(name not in DATASETS for name in values["datasets"]):
        parser.error("datasets must contain one or more supported dataset names")
    if values["num_classes"] < 1 or values["rows"] < 1:
        parser.error("num_classes and rows must be positive")
    if values["dpi"] <= 0 or values["font_size"] <= 0 or values["title_font_size"] <= 0:
        parser.error("dpi and font sizes must be positive")
    if values["border_width"] < 0 or values["pad_inches"] < 0:
        parser.error("border width and padding must be non-negative")
    if values["title_pad"] < 0 or values["figure_title_pad"] < 0:
        parser.error("title spacing must be non-negative")
    if not isinstance(values["show_title"], bool) or not isinstance(values["show_figure_title"], bool):
        parser.error("show_title and show_figure_title must be true or false")
    if len(values["figsize"]) != 2 or any(size <= 0 for size in values["figsize"]):
        parser.error("figsize must contain two positive values")
    return values


def load_class_names(path: Path):
    with path.open(encoding="utf-8") as stream:
        class_index = json.load(stream)
    if len(class_index) != 1000:
        raise ValueError(f"Expected 1000 ImageNet classes in {path}")
    by_index = {index: names[1].replace("_", " ") for index, names in class_index.items()}
    by_wnid = {names[0]: names[1].replace("_", " ") for names in class_index.values()}
    return by_index, by_wnid


def find_categories(root: Path):
    categories = []
    for directory in sorted(path for path in root.rglob("*") if path.is_dir()):
        images = [path for path in directory.iterdir()
                  if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
        if images:
            categories.append((directory.name, images))
    return categories


def sample_categories(root: Path, count: int, seed: int):
    categories = find_categories(root)
    if len(categories) < count:
        raise ValueError(f"Found {len(categories)} image categories under {root}; requested {count}")
    rng = random.Random(seed)
    selected = rng.sample(categories, count)
    return [(name, rng.choice(images)) for name, images in selected]


def style_axis(axis, image, args):
    tile = Image.new("RGB", (256, 256), "white")
    thumbnail = ImageOps.contain(image.convert("RGB"), tile.size)
    tile.paste(thumbnail, ((256 - thumbnail.width) // 2, (256 - thumbnail.height) // 2))
    axis.imshow(tile, interpolation="nearest")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(args["border_width"] > 0)
        spine.set_color(args["border_color"])
        spine.set_linewidth(args["border_width"])


def make_contact_sheet(name: str, root: Path, output: Path, seed: int, args, class_names,
                       *, progress_position: int = 0, log_fn=None):
    """Save the sampled display pixels so future restyling needs no raw dataset."""
    import csv
    from publication_style import chart_csv_output
    from publication_style import copy_plot_asset, PUBLICATION_DEFAULTS
    from plot_dataset_gallery import render
    selected = sample_categories(root, args["num_classes"], seed)
    bundle = output.parent
    assets = bundle / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    rows = []
    progress = tqdm(
        enumerate(selected),
        total=len(selected),
        desc=f"{name} gallery",
        unit="class",
        position=progress_position,
        leave=(progress_position == 0),
        disable=not sys.stderr.isatty(),
    )
    for index, (category, path) in progress:
        label = class_names[0].get(category) if name == "imagenetv2" else class_names[1].get(category)
        if label is None:
            raise ValueError(f"No ImageNet class name for {name} category {category}")
        with Image.open(path) as image:
            tile = Image.new("RGB", (256, 256), "white")
            thumbnail = ImageOps.contain(image.convert("RGB"), tile.size)
            tile.paste(thumbnail, ((256-thumbnail.width)//2, (256-thumbnail.height)//2))
            asset = assets / f"{index:03d}_{category}.png"
            tile.save(asset)
        rows.append({"category": category, "label": label,
                     "thumbnail": str(asset.relative_to(bundle)), "source": str(path.resolve())})
    with chart_csv_output(bundle / "gallery_data.csv") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    keys = ("rows", "figsize", "dpi", "font_size", "title_font_size", "show_title", "title_pad",
            "show_figure_title", "figure_title_pad", "pad_inches")
    config = {key: args[key] for key in keys}
    config.update(dataset=name, seed=seed, data={"input": "gallery_data.csv"},
                  publication={**PUBLICATION_DEFAULTS, **args.get("publication", {})})
    config_path = bundle / "gallery_config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    copy_plot_asset(Path(__file__).with_name("plot_dataset_gallery.py"), bundle / "plot_dataset_gallery.py")
    paths = render(config_path)
    emit = log_fn or (lambda msg: print(msg, flush=True))
    emit(f"[SUCCESS] {name}: saved {len(selected)} classes and portable gallery bundle to {bundle}")
    return paths



def main():
    args = parse_args()
    args["output_root"] = new_execution(args["output_root"])
    writable(args["output_root"] / "metadata/resolved_config.yaml").write_text(
        yaml.safe_dump({k: str(v) if isinstance(v, Path) else v for k, v in args.items()}, sort_keys=False))
    try:
        class_names = load_class_names(args["class_index"])
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(f"[FAIL] Cannot load class index: {error}") from error
    with OverallProgress(len(args["datasets"]), desc="Overall", unit="datasets") as overall:
        for index, name in enumerate(args["datasets"]):
            root = args["data_root"] / name
            if name == "imagenet" and (root / "train").is_dir():
                root = root / "train"
            if not root.is_dir():
                raise SystemExit(f"[FAIL] Dataset directory does not exist: {root}")
            overall.start_subtask()
            overall.write(f"[INFO] {name}: selecting {args['num_classes']} classes from {root}")
            try:
                make_contact_sheet(
                    name, root, args["output_root"] / name / "plots" / "contact_sheet.png",
                    args["seed"] + index, args, class_names,
                    progress_position=overall.child_position(0),
                    log_fn=overall.write,
                )
            except (OSError, ValueError) as error:
                overall.advance(1, failed=1, finish_active=1)
                raise SystemExit(f"[FAIL] {name}: {error}") from error
            overall.advance(1, finish_active=1)
    writable(args["output_root"] / "metadata/COMPLETED.json").write_text(
        json.dumps({"status": "complete"}, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
