"""Redraw a dataset contact sheet from its saved thumbnails and CSV manifest."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import yaml

from publication_style import save_publication_figure, validate_publication


def render(config_path, data_path=None):
    config_path = Path(config_path).resolve()
    config = validate_publication(yaml.safe_load(config_path.read_text()))
    data_path = Path(data_path) if data_path else config_path.parent / config['data']['input']
    with data_path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('Empty gallery manifest')
    columns = math.ceil(len(rows) / config['rows'])
    fig, axes = plt.subplots(config['rows'], columns, figsize=config['figsize'], squeeze=False)
    for axis, row in zip(axes.flat, rows):
        with Image.open(config_path.parent / row['thumbnail']) as im:
            axis.imshow(im, interpolation='nearest')
        axis.set_xticks([])
        axis.set_yticks([])
        if config['show_title']:
            axis.set_title(textwrap.fill(row['label'], width=22), fontsize=config['font_size'],
                           pad=config['title_pad'])
    for axis in axes.flat[len(rows):]:
        axis.axis('off')
    top = .97
    if config['show_figure_title']:
        fig.suptitle(f"{config['dataset']}: {len(rows)} randomly selected classes",
                     fontsize=config['title_font_size'], y=top, va='top')
        top -= (config['title_font_size'] + config['figure_title_pad']) / (72*config['figsize'][1])
    if config['show_title']:
        top -= (config['font_size'] + config['title_pad']) / (72*config['figsize'][1])
    spacing = .18 if config['show_title'] else .06
    grid_height = config['figsize'][0]*.94/columns * (config['rows']+spacing*(config['rows']-1))
    bottom = max(.04, top-grid_height/config['figsize'][1])
    fig.subplots_adjust(left=.03, right=.97, top=top, bottom=bottom, hspace=spacing, wspace=.06)
    paths = []
    for fmt in ('png', 'pdf'):
        path = config_path.parent / fmt / f'contact_sheet.{fmt}'
        path.parent.mkdir(parents=True, exist_ok=True)
        save_publication_figure(fig, path, config=config, dpi=config['dpi'],
                                bbox_inches='tight', pad_inches=config['pad_inches'])
        paths.append(str(path))
    plt.close(fig)
    return paths


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('gallery_config.yaml'))
    parser.add_argument('--data', type=Path)
    args = parser.parse_args()
    print(json.dumps(render(args.config, args.data), indent=2))
