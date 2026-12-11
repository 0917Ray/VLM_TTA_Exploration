"""Shared Luojia × CityU rendering, copied beside every portable plot script.

This module changes artist appearance only. Input values, normalization, error
definitions, category order, and axis limits belong to each experiment plotter.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from functools import wraps
import io
import math
from pathlib import Path
import shutil

import matplotlib as mpl
from matplotlib import colors as mc
from matplotlib.collections import PathCollection
from matplotlib.container import BarContainer
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, StepPatch
from matplotlib.legend_handler import HandlerBase
import numpy as np

try:
    import fontTools.subset  # noqa: F401 — ensure cmap.closure_glyphs is bound before any sys.modules patch
except ImportError:  # pragma: no cover
    pass

LINE_PALETTE = ['#004E51', '#971B49', '#4C79A2', '#BE8747', '#80587E']
BAR_PALETTE = ['#9BBEC0', '#4C79A2', '#CC95A1', '#80587E', '#971B49']
PUBLICATION_DEFAULTS = {
    'transparent': True,
    'spine_width': 2.5,
    'frame_color': '#283236',
    'grid_color': '#DCE3E5',
    'grid_alpha': 0.80,
    'minor_grid_alpha': 0.0,
    'bar_knockout': True,
    'histogram_outline': True,
    'bar_edge_color': '#182024',
    'bar_edge_width': 1.95,
    'grouped_edge_width': 1.70,
    'marker': 'o',
    'marker_size': 5.8,
    'marker_face_alpha': 0.30,
    'marker_edge_width': 1.65,
    'marker_knockout': True,
    'stagger_markers': True,
    'x_margin': 0.022,
    'rounded_tiles': True,
    'tile_size': 0.82,
    'tile_rounding': 0.12,
    'tile_edge_width': 1.60,
    'tile_glaze': 0.54,
    # Enable only for comparisons with a defined optimization direction.
    'best_star': False,
    'higher_is_better': True,
    'star_size': 9.0,
    'star_inner_ratio': 0.50,
    'star_offset_points': 19.0,
}


def validate_publication(config):
    supplied = config.get('publication', {})
    if not isinstance(supplied, dict):
        raise ValueError('publication must be a mapping')
    unknown = set(supplied) - set(PUBLICATION_DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown publication.{sorted(unknown)[0]}')
    settings = {**PUBLICATION_DEFAULTS, **supplied}
    for key, value in settings.items():
        default = PUBLICATION_DEFAULTS[key]
        field = 'publication.' + key
        if isinstance(default, bool):
            if type(value) is not bool:
                raise ValueError(f'{field} must be a boolean')
        elif isinstance(default, (int, float)):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{field} must be a finite nonnegative number')
            if key in {'grid_alpha', 'minor_grid_alpha', 'marker_face_alpha',
                       'tile_glaze', 'x_margin'} and value > 1:
                raise ValueError(f'{field} must be in [0, 1]')
            if key in {'tile_size', 'star_inner_ratio'} and not 0 < value < 1:
                raise ValueError(f'{field} must be in (0, 1)')
        elif key.endswith('color'):
            if not mc.is_color_like(value):
                raise ValueError(f'{field} must be a color')
        elif key == 'marker':
            from matplotlib.markers import MarkerStyle
            try:
                MarkerStyle(value)
            except (ValueError, TypeError) as error:
                raise ValueError(f'{field} must be a Matplotlib marker') from error
    config['publication'] = settings
    return config


def publication_config(loader):
    """Validate the shared section before a caller reads experimental data."""
    @wraps(loader)
    def wrapped(*args, **kwargs):
        return validate_publication(loader(*args, **kwargs))
    return wrapped


def tint_on_white(color, alpha):
    rgb = np.asarray(mc.to_rgb(color))
    return (*((1 - alpha) + alpha * rgb), 1.0)


def copy_plot_asset(source, destination):
    """Copy data verbatim; ship the shared style with every script snapshot."""
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)
    if destination.suffix == '.py':
        support = Path(__file__).resolve()
        target = destination.parent / support.name
        if support != target.resolve():
            shutil.copy2(support, target)


@contextmanager
def chart_csv_output(path):
    """Write a chart export only if its bytes changed; preserve redraw mtimes."""
    path = Path(path)
    stream = io.StringIO(newline='')
    yield stream
    content = stream.getvalue().encode('utf-8')
    if not path.exists() or path.read_bytes() != content:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def crown_path(inner_ratio=0.5):
    theta = np.pi / 2 + np.arange(10) * np.pi / 5
    radii = np.where(np.arange(10) % 2 == 0, 1., inner_ratio)
    vertices = np.column_stack([radii * np.cos(theta), radii * np.sin(theta)])
    return MplPath(np.vstack([vertices, vertices[0]]),
                   [MplPath.MOVETO] + [MplPath.LINETO] * 9 + [MplPath.CLOSEPOLY])


class _CrownLegend:
    def __init__(self, colors):
        self.colors = sorted(colors)


class _CrownHandler(HandlerBase):
    def create_artists(self, legend, handle, xd, yd, width, height, fontsize, transform):
        vertices = crown_path().vertices[:-1] * fontsize * .42
        vertices += [xd + width*.5, yd + height*.48]
        if len(handle.colors) == 1:
            return [Polygon(vertices, facecolor=handle.colors[0], edgecolor='#0C1012',
                            linewidth=1.05, joinstyle='miter', transform=transform)]
        return [Polygon(vertices[:6], facecolor=handle.colors[0], edgecolor='none', transform=transform),
                Polygon(np.vstack([vertices[5:], vertices[0]]), facecolor=handle.colors[1],
                        edgecolor='none', transform=transform),
                Polygon(vertices, facecolor='none', edgecolor='#0C1012', linewidth=1.05,
                        joinstyle='miter', transform=transform)]


def _bars(axis, settings):
    containers = [c for c in axis.containers if isinstance(c, BarContainer)]
    grouped = len(containers) > 1
    base_colors = {}
    for container in containers:
        for bar in container.patches:
            face = bar.get_facecolor()
            base_colors[bar] = face[:3]
            if settings['bar_knockout']:
                bar.set_facecolor(tint_on_white(face, face[3]))
                bar.set_alpha(None)
            bar.set_edgecolor(settings['bar_edge_color'])
            bar.set_linewidth(settings['grouped_edge_width' if grouped else 'bar_edge_width'])
    if not settings['best_star'] or not containers:
        return
    ticks = axis.get_xticks()
    groups = {}
    tagged = any(hasattr(b, '_publication_best') for c in containers for b in c.patches)
    errors = {}
    for container in containers:
        if container.errorbar:
            for collection in container.errorbar.lines[2]:
                for segment in collection.get_segments():
                    if len(segment):
                        errors[round(float(segment[0, 0]), 10)] = float(np.max(segment[:, 1]))
        for bar in container.patches:
            if bar.get_visible() and np.isfinite(bar.get_height()):
                if tagged and not getattr(bar, '_publication_best', False):
                    continue
                center = bar.get_x() + bar.get_width() / 2
                key = int(np.argmin(abs(ticks - center))) if len(ticks) else 0
                groups.setdefault(id(bar) if tagged else key if grouped else 0, []).append(bar)
    handles, labels = axis.get_legend_handles_labels()
    star_colors = set()
    for bars in groups.values():
        optimum = (max if settings['higher_is_better'] else min)(b.get_height() for b in bars)
        for bar in bars:
            if not math.isclose(bar.get_height(), optimum, abs_tol=1e-9, rel_tol=0):
                continue
            color = base_colors[bar]
            # Select the same cool/warm family as the winning bar.
            star_color = '#971B49' if color[0] > color[1] else '#004E51'
            star_colors.add(star_color)
            from matplotlib.transforms import ScaledTranslation
            transform = axis.transData + ScaledTranslation(
                0, settings['star_offset_points']/72, axis.figure.dpi_scale_trans)
            center = bar.get_x() + bar.get_width()/2
            axis.plot([center], [errors.get(round(center, 10), bar.get_height())],
                      transform=transform, linestyle='none',
                      marker=crown_path(settings['star_inner_ratio']),
                      markersize=settings['star_size'], markerfacecolor=star_color,
                      markeredgecolor='#0C1012', markeredgewidth=1.15,
                      zorder=8, clip_on=False)
    if star_colors and 'Best result' not in labels and config_legend_enabled(axis):
        handles.append(_CrownLegend(star_colors))
        labels.append('Best result')
        old = axis.get_legend()
        kwargs = {'loc': old._loc, 'frameon': old.get_frame_on(),
                  'ncol': max(1, old._ncols),
                  'bbox_to_anchor': old.get_bbox_to_anchor().transformed(axis.transAxes.inverted())}
        axis.legend(handles, labels, handler_map={_CrownLegend: _CrownHandler()}, **kwargs)


def config_legend_enabled(axis):
    return axis.get_legend() is not None


def _curves(axis, settings):
    used = []
    candidates = [line for line in axis.lines
                  if isinstance(line.get_marker(), str)
                  and line.get_marker() not in (None, 'None', 'none', '', '_', '|', '*')]
    shared_x = (len(candidates) > 1 and all(
        np.array_equal(candidates[0].get_xdata(), line.get_xdata()) for line in candidates))
    for line in axis.lines:
        if line.get_marker() in (None, 'None', 'none', '', '_', '|', '*'):
            continue
        # Preserve explicit crown/optimal markers and errorbar caps.
        if not isinstance(line.get_marker(), str):
            continue
        x = np.asarray(line.get_xdata(), dtype=float)
        if len(x) < 1:
            continue
        color = line.get_color()
        line.set_marker(settings['marker'])
        line.set_markersize(settings['marker_size'])
        line.set_markeredgecolor(mc.to_rgb(color))
        line.set_markeredgewidth(settings['marker_edge_width'])
        face = (tint_on_white(color, settings['marker_face_alpha']) if settings['marker_knockout']
                else mc.to_rgba(color, settings['marker_face_alpha']))
        line.set_markerfacecolor(face)
        if settings['marker_knockout']:
            # Line alpha also attenuates marker faces; encode it in the stroke.
            rgba = mc.to_rgba(color, line.get_alpha())
            line.set_alpha(None)
            line.set_color(rgba)
        indices = line.get_markevery()
        if indices is None:
            indices = (np.arange(candidates.index(line), len(x), len(candidates), dtype=int)
                       if shared_x and settings['stagger_markers'] and len(x) > 2
                       else np.arange(len(x), dtype=int))
        elif isinstance(indices, int):
            indices = np.arange(0, len(x), indices)
        if settings['stagger_markers'] and isinstance(indices, (list, np.ndarray)):
            available = list(indices)
            # Repeated spectral ranks are sampled on alternating positions.
            if used:
                alternate = [i for i in available if not any(np.isclose(x[i], u, rtol=1e-10, atol=1e-12) for u in used)]
                if alternate:
                    available = alternate
                elif len(x) > 2:
                    available = np.arange(1, len(x), max(2, len(x)//12)).tolist()
            line.set_markevery(available)
            used.extend(x[available].tolist())
    if used and settings['x_margin']:
        low, high = axis.get_xlim()
        measured = np.asarray(used)
        pad = (high - low) * settings['x_margin']
        axis.set_xlim(min(low, measured.min()-pad), max(high, measured.max()+pad))


def _tiles(axis, settings):
    if not settings['rounded_tiles']:
        return
    for image in list(axis.images):
        values = image.get_array()
        if values.ndim != 2:  # Dataset photographs retain their original colors.
            continue
        cmap = copy.copy(image.get_cmap())
        size = settings['tile_size']
        for row in range(values.shape[0]):
            for col in range(values.shape[1]):
                color = cmap(image.norm(values[row, col]))
                tile = FancyBboxPatch((col-size/2, row-size/2), size, size,
                    boxstyle=f"round,pad=0.02,rounding_size={settings['tile_rounding']}",
                    facecolor=tint_on_white(color, settings['tile_glaze']),
                    edgecolor='#1E272B', linewidth=settings['tile_edge_width'], zorder=1)
                axis.add_patch(tile)
        # Keep the scalar mappable (and original normalization) for the colorbar.
        from matplotlib.colors import ListedColormap
        image.set_cmap(ListedColormap([tint_on_white(cmap(v), settings['tile_glaze'])
                                     for v in np.linspace(0, 1, 256)]))
        image.set_visible(False)
        for text in axis.texts:
            text.set_color('#161E22')
            text.set_fontweight('bold')
        axis.grid(False, which='both')


def style_figure(figure, config):
    """Finalize once before PNG/PDF export; no process-wide monkey patches."""
    if getattr(figure, '_publication_styled', False):
        return
    settings = validate_publication(config)['publication']
    for axis in figure.axes:
        if not axis.axison:
            continue
        is_colorbar = axis.get_label() == '<colorbar>'
        axis.set_facecolor('none' if settings['transparent'] else 'white')
        axis.set_axisbelow(True)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color(settings['frame_color'])
            spine.set_linewidth(settings['spine_width'])
        axis.tick_params(which='both', direction='in', top=not is_colorbar,
                         right=True, color=settings['frame_color'])
        axis.tick_params(which='major', length=4.2, width=1.1)
        axis.tick_params(which='minor', length=2.2, width=0.8)
        for grid in axis.get_xgridlines() + axis.get_ygridlines():
            grid.set_color(settings['grid_color'])
            grid.set_linewidth(0.75)
            grid.set_linestyle('--')
            grid.set_alpha(settings['grid_alpha'])
        if settings['minor_grid_alpha'] == 0:
            axis.grid(False, which='minor')
        if not is_colorbar:
            _bars(axis, settings)
            if settings['histogram_outline']:
                # Superposed histograms need outlines so both populations show.
                for patch in axis.patches:
                    if isinstance(patch, StepPatch):
                        color = patch.get_edgecolor()
                        patch.set_fill(False)
                        patch.set_alpha(1.0)
                        patch.set_edgecolor(mc.to_rgb(color))
                        patch.set_linewidth(1.7)
            _curves(axis, settings)
            _tiles(axis, settings)
            # Legend artists are independent copies made before final styling.
            legend = axis.get_legend()
            if legend:
                for patch in legend.get_patches():
                    if not isinstance(patch, Rectangle):
                        continue
                    face = patch.get_facecolor()
                    patch.set_alpha(None)
                    patch.set_facecolor(tint_on_white(face, face[3]))
                    patch.set_edgecolor(settings['bar_edge_color'])
                    patch.set_linewidth(settings['grouped_edge_width'])
                for line in legend.get_lines():
                    if isinstance(line.get_marker(), str) and line.get_marker() not in ('', 'None', 'none', '_', '|', '*'):
                        line.set_marker(settings['marker'])
                        line.set_markerfacecolor(tint_on_white(line.get_color(), settings['marker_face_alpha']))
                        line.set_markeredgewidth(settings['marker_edge_width'])
                        line.set_alpha(None)
    figure.set_facecolor('none' if settings['transparent'] else 'white')
    figure._publication_styled = True


def save_publication_figure(figure, filename, *, config, **kwargs):
    style_figure(figure, config)
    kwargs['transparent'] = config['publication']['transparent']
    with mpl.rc_context({'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'}):
        figure.savefig(filename, **kwargs)
